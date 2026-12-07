# orchestration, following the pipeline:
#   normal:  config -> data -> train -> eval -> plot -> report
#   resume:  train (whatever's left) -> eval -> plot -> report
# (train/eval are interleaved per target epoch: see _train_and_eval below)

import csv
import json
import os
from datetime import datetime

from torch.nn import BCEWithLogitsLoss
from tqdm import tqdm

from model import config as model_config
from experiments.log import Log
from experiments.dashboard import Dashboard, Status, TIMESTAMP_FORMAT
from experiments.data import DataManager
from experiments.plots import ComparisonPlots, PredictGridPlotter
from experiments.report import Report
from experiments.train import CheckpointManager, TrainingManager


class ModelRun:
	def __init__(self, run_spec, model, model_hash, model_dir, current_epoch, history, cumulative_time):
		self.run_spec = run_spec
		self.model = model
		self.model_hash = model_hash
		self.model_dir = model_dir
		self.current_epoch = current_epoch
		self.history = history
		self.cumulative_time = cumulative_time


class ModelResult:
	def __init__(self, label, model, run_spec, model_hash, history, num_params, training_time_seconds):
		self.label = label
		self.model = model
		self.run_spec = run_spec
		self.model_hash = model_hash
		self.history = history
		self.num_params = num_params
		self.training_time_seconds = training_time_seconds
		self.checkpoints = []  # [{'epoch': int, 'results': [...]}]


class ExperimentRunner:
	def __init__(self, cfg):
		self.cfg = cfg
		self.device = model_config.DEVICE
		self.out_root = cfg.output_root
		self.checkpoint_mgr = CheckpointManager(self.out_root)

	def _model_dir(self, run_spec):
		return os.path.join(self.out_root, f'{run_spec.class_name}_{run_spec.arch_label}')

	def _prepare(self, run_spec):
		model = run_spec.build_model().to(self.device)
		signature = TrainingManager.architecture_signature(model)
		model_hash = TrainingManager.hash_signature(signature)
		model_dir = self._model_dir(run_spec)
		os.makedirs(model_dir, exist_ok=True)

		arch_config_path = os.path.join(model_dir, 'config.json')
		if os.path.exists(arch_config_path):
			with open(arch_config_path) as f:
				existing = json.load(f)
			if existing['hash'] != model_hash:
				# arch_label (e.g. ft16_d3) is cosmetic and not guaranteed
				# unique -- this dir was last written by a structurally
				# different model (e.g. a Block edit that didn't change
				# enc/dec channels at all), so continuing would silently
				# mix or overwrite checkpoints from two incompatible models
				raise RuntimeError(
					f'{model_dir} holds a different architecture than the current code builds '
					f'(on-disk hash {existing["hash"]}, current hash {model_hash}) -- the model/network.py '
					f'code changed without changing enc_channels/dec_channels. Move or delete {model_dir} '
					f'(and its entry in checkpoints/index.json) before continuing.'
				)
		else:
			with open(arch_config_path, 'w') as f:
				json.dump({
					'model_key': run_spec.model_key, 'class_name': run_spec.class_name,
					'enc_channels': list(run_spec.enc_channels), 'dec_channels': list(run_spec.dec_channels),
					'hash': model_hash, 'architecture_signature': signature,
				}, f, indent='\t')

		latest = self.checkpoint_mgr.find_latest(model_hash, self.cfg.seed)
		if latest is not None:
			ckpt = self.checkpoint_mgr.load_into(model, latest)
			Log.info(f'{run_spec.short_label}: resuming from epoch {latest["epoch"]} (hash {model_hash}, seed {self.cfg.seed})')
			return ModelRun(run_spec, model, model_hash, model_dir, latest['epoch'], ckpt['history'], latest['training_time_seconds'])
		return ModelRun(run_spec, model, model_hash, model_dir, 0, {'train_loss': [], 'test_loss': []}, 0.0)

	def _train_and_eval(self, run, target_epochs, data, grid_plotter):
		# train (whatever's left to reach each target) -> eval, per target
		seed = self.cfg.seed
		existing = {c['epoch']: c for c in self.checkpoint_mgr.list_checkpoints(run.model_hash, seed)}
		trainer = None
		checkpoints_out = []

		for target in target_epochs:
			if run.current_epoch > target:
				# already past this target (e.g. a previous run used a
				# different epochs-per-checkpoint); can't go back
				continue

			if target in existing:
				if run.current_epoch != target:
					ckpt = self.checkpoint_mgr.load_into(run.model, existing[target])
					run.current_epoch = target
					run.history = ckpt['history']
					run.cumulative_time = existing[target]['training_time_seconds']

				# a reused checkpoint's eval results can't have changed --
				# its weights are frozen, so only render if they're missing
				metrics_path = os.path.join(run.model_dir, f'predict_metrics_ep{run.current_epoch}_s{seed}.csv')
				try:
					results = Report.read_csv_rows(metrics_path)
					Log.info(f'{run.run_spec.short_label}: epoch {run.current_epoch} already evaluated, reusing {metrics_path}')
				except FileNotFoundError:
					results = grid_plotter.render_grid(run.model, data.eval_images, run.model_dir, run.current_epoch, seed, f'{run.run_spec.short_label} - epoch {run.current_epoch} (seed {seed})')
					# deliberately not touching training_curve/history_s*.json
					# here: run.history is this checkpoint's frozen snapshot,
					# which could be older/shorter than what's already saved
					# there if this isn't the model's latest checkpoint

			else:
				if trainer is None:
					trainer = TrainingManager(run.model, data.train_loader, data.test_loader, self.device, self.cfg.lr)
				start_epoch = run.current_epoch
				elapsed, epoch_batches = trainer.train(target - run.current_epoch, run.history, label=run.run_spec.short_label)
				run.cumulative_time += elapsed
				run.current_epoch = target
				self._save_train_order(run.model_dir, seed, start_epoch, epoch_batches)
				self.checkpoint_mgr.save(run.model, run.run_spec, run.model_hash, target, run.cumulative_time, run.history, seed)
				results = grid_plotter.render_grid(run.model, data.eval_images, run.model_dir, run.current_epoch, seed, f'{run.run_spec.short_label} - epoch {run.current_epoch} (seed {seed})')
				grid_plotter.render_training_curve(run.history, run.model_dir, run.current_epoch, seed, run.run_spec.short_label)
				self._save_model_history(run, seed)

			checkpoints_out.append({'epoch': run.current_epoch, 'results': results})

		return checkpoints_out

	def _save_model_history(self, run, seed):
		run.history['num_params'] = sum(p.numel() for p in run.model.parameters())
		run.history['training_time_seconds'] = run.cumulative_time
		run.history['bottleneck_shape'] = getattr(run.model, 'bottleneck_shape', None)
		with open(os.path.join(run.model_dir, f'history_s{seed}.json'), 'w') as f:
			json.dump(run.history, f, indent='\t')

	@staticmethod
	def _save_train_order(model_dir, seed, start_epoch, epoch_batches):
		# appended to, never overwritten: a resumed/later invocation only
		# ever adds rows for epochs it actually (re)trains, so earlier
		# epochs' recorded order from a prior invocation is untouched
		path = os.path.join(model_dir, f'train_order_s{seed}.csv')
		write_header = not os.path.exists(path)
		with open(path, 'a', newline='') as f:
			writer = csv.writer(f)
			if write_header:
				writer.writerow(['epoch', 'batch', 'image'])
			for i, batches in enumerate(epoch_batches):
				epoch = start_epoch + i + 1
				for batch_idx, paths in enumerate(batches):
					for image_path in paths:
						writer.writerow([epoch, batch_idx, image_path])

	@staticmethod
	def _plot_comparison(run_dir, all_results, data, device, loss_fn):
		if not all_results:
			Log.warn(f'{run_dir}: no models to plot, skipping')
			return
		plots = ComparisonPlots(run_dir)
		plot_steps = [
			('training curves', lambda: plots.training_curves(all_results)),
			('generalization gap', lambda: plots.generalization_gap(all_results)),
			('final metrics bar', lambda: plots.final_metrics_bar(all_results)),
			('loss distribution', lambda: plots.loss_distribution_over_epochs(all_results)),
			('qualitative grid', lambda: plots.qualitative_grid(all_results, data.eval_images, device, loss_fn, max_images=5)),
			('overlay grid', lambda: plots.overlay_grid(all_results, data.eval_images, device, loss_fn, max_images=5)),
			('summary table', lambda: plots.summary_table(all_results)),
		]
		for _, step in tqdm(plot_steps, desc='plot'):
			step()
		plots.video_comparison(all_results, device, loss_fn)

	def run(self, run_specs=None, timestamp=None):
		# run_specs/timestamp are only passed by Resumer: reusing the exact
		# specs and directory of a past (possibly interrupted, possibly
		# already-complete) run, instead of this run's own freshly-expanded
		# specs and a new timestamp, is the entire resume mechanism -- every
		# model below already resumes at the checkpoint/epoch level on its
		# own, so replaying the same pipeline into the same directory just
		# does the right amount of work whether 0%, 50%, or 100% done
		target_epochs = self.cfg.target_epochs()
		if run_specs is None:
			run_specs = self.cfg.run_specs()

		Log.info(f'config: {json.dumps(self.cfg.to_dict())}')
		Log.info(f'target epochs: {target_epochs} (seed {self.cfg.seed})')
		for spec in run_specs:
			Log.info(f'will train: {spec.short_label}  enc={spec.enc_channels} dec={spec.dec_channels} (seed {self.cfg.seed})')

		DataManager.set_seed(self.cfg.seed)
		data = DataManager(self.cfg.batch_size, self.cfg.seed, self.cfg.num_eval_images).build()
		loss_fn = BCEWithLogitsLoss()
		grid_plotter = PredictGridPlotter(self.device, loss_fn)

		if timestamp is None:
			timestamp = datetime.now().strftime(TIMESTAMP_FORMAT)
		run_dir = os.path.join(self.out_root, timestamp)
		os.makedirs(run_dir, exist_ok=True)
		config_to_save = self.cfg.to_dict()
		config_to_save['run_specs'] = [
			{'model_key': s.model_key, 'enc_channels': list(s.enc_channels), 'dec_channels': list(s.dec_channels)}
			for s in run_specs
		]
		with open(os.path.join(run_dir, 'config.json'), 'w') as f:
			json.dump(config_to_save, f, indent='\t')

		# the train/test split itself doesn't change epoch to epoch (every
		# epoch sees the same two sets in full, just reshuffled within
		# train); recorded here, once per run, as the fixed reference for
		# "what images could this epoch's loss even be reacting to"
		with open(os.path.join(run_dir, 'train_images.txt'), 'w') as f:
			f.write('\n'.join(data.train_images))
		with open(os.path.join(run_dir, 'test_images.txt'), 'w') as f:
			f.write('\n'.join(data.test_images))

		# build+train one model fully before touching the next: nn.Module
		# init and DataLoader shuffling both draw from the global RNG, so
		# building every model upfront would make each model's result
		# depend on which/how-many sibling models run alongside it in this
		# same invocation. reseeding right before each model keeps every
		# model's result reproducible and independent of its siblings.
		runs = []
		all_results, manifest_entries = [], []
		for spec in run_specs:
			DataManager.set_seed(self.cfg.seed)
			run = self._prepare(spec)
			runs.append(run)

			Log.info(f'{run.run_spec.short_label}: targeting epochs {target_epochs} (seed {self.cfg.seed})')
			checkpoints_out = self._train_and_eval(run, target_epochs, data, grid_plotter)
			Status.note_model(self.out_root, timestamp, run.run_spec, run.model_hash, self.cfg.seed, checkpoints_out)
			Status.write_run_status(run_dir, 'training', runs, self.cfg.seed)

			if not checkpoints_out:
				Log.warn(f'{run.run_spec.short_label}: no checkpoints reached (hash {run.model_hash}, seed {self.cfg.seed} already past every target), skipping from comparison')
				continue

			result = ModelResult(run.run_spec.short_label, run.model, run.run_spec, run.model_hash, run.history, run.history.get('num_params', 0), run.cumulative_time)
			result.checkpoints = checkpoints_out
			all_results.append(result)
			manifest_entries.append({
				'label': run.run_spec.short_label, 'model_key': run.run_spec.model_key, 'hash': run.model_hash,
				'enc_channels': list(run.run_spec.enc_channels), 'dec_channels': list(run.run_spec.dec_channels),
				'output_dir': os.path.relpath(run.model_dir, self.out_root),
			})

		with open(os.path.join(run_dir, 'manifest.json'), 'w') as f:
			json.dump({'config': self.cfg.to_dict(), 'models': manifest_entries}, f, indent='\t')

		Status.set_run_stage(self.out_root, timestamp, 'plotting')
		Status.write_run_status(run_dir, 'plotting', runs, self.cfg.seed)
		self._plot_comparison(run_dir, all_results, data, self.device, loss_fn)
		Log.info(f'plots written to {run_dir} (seed {self.cfg.seed})')

		Status.set_run_stage(self.out_root, timestamp, 'reporting')
		Status.write_run_status(run_dir, 'reporting', runs, self.cfg.seed)
		report = Report.load(self.out_root, timestamp)
		report.save()
		report.print()

		Status.set_run_stage(self.out_root, timestamp, 'complete')
		Status.write_run_status(run_dir, 'complete', runs, self.cfg.seed)
		Dashboard.build(self.out_root)

		Log.info(f'experiment outputs written to {run_dir} (seed {self.cfg.seed})')
		return run_dir
