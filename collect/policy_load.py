"""Policy checkpoint yükleme ve repodaki ortam runner'ının kurulması (third_party'ye dokunmadan).

load_policy, UQ_test/eval_together.py:51-85'teki get_policy mantığının aynısıdır: checkpoint'teki
cfg ile workspace kurulur, payload yüklenir, EMA modeli (use_ema ise) eval modunda döner. Flow
policy değerlendirmede 1 inference adımıyla çalışır (eval_together.py:36-45).
"""
import pathlib
import sys

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
FD_DIR = PROJECT_DIR / "third_party" / "FAIL-Detect"
if str(FD_DIR) not in sys.path:
    sys.path.insert(0, str(FD_DIR))

FD_RUNNER = "diffusion_policy.env_runner.robomimic_image_runner_FAIL-Detect.RobomimicImageRunner"
FLOW_POLICY = "diffusion_policy.policy.flow_unet_hybrid_image_policy.DiffusionUnetHybridImagePolicy"
FLOW_INFERENCE_STEPS = 1  # eval_together.py:36-45 (flow, square)


def dataset_path(task):
    return PROJECT_DIR / "data" / "robomimic" / "datasets" / task / "ph" / "image_abs.hdf5"


def load_policy(ckpt_path, device, out_dir, num_inference_steps=FLOW_INFERENCE_STEPS):
    import dill
    import hydra
    import torch
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("eval", eval, replace=True)

    payload = torch.load(open(ckpt_path, "rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    cfg.policy._target_ = FLOW_POLICY
    cfg.policy.num_inference_steps = num_inference_steps
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=str(out_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(device)
    policy.eval()
    epoch = dill.loads(payload["pickles"]["epoch"]) if "epoch" in payload["pickles"] else None
    del payload, workspace
    return policy, cfg, epoch


def make_runner(cfg, seeds_start, n_seeds, n_envs, out_dir, max_steps=400, n_obs_steps=None):
    """FAIL-Detect runner'ı: test seed'leri seeds_start .. seeds_start+n_seeds-1, video yok.
    Döngü runner.run ile değil, çağıran tarafta kurulur (env, env_init_fn_dills, env_seeds kullanılır).
    n_obs_steps verilirse ortam o kadar son gözlem döndürür (policy yine son 2'sini kullanır)."""
    import hydra
    rc = cfg.task.env_runner.copy()
    rc._target_ = FD_RUNNER
    rc.dataset_path = str(dataset_path(cfg.task.task_name if "task_name" in cfg.task else "square"))
    rc.n_train, rc.n_train_vis = 0, 0
    rc.n_test, rc.n_test_vis = n_seeds, 0
    rc.test_start_seed = seeds_start
    rc.n_envs = n_envs
    rc.max_steps = max_steps
    if n_obs_steps is not None:
        rc.n_obs_steps = n_obs_steps
    return hydra.utils.instantiate(rc, output_dir=str(out_dir))
