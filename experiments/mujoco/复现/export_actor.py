"""Export the deterministic actor; validate it against the PPO runner's own implementation."""

import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
import torch

SHA = "64cd4ff131186f8148dc09b71f943c9c584eb9d9f35a235ea6a6b145963846ca"
TASK_SHA = "36ef7228191f9149f5d09589c8053589c7eec4dce71fc9d731e224366652308e"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def original_policy(checkpoint, config_path, task_bundle):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if digest(checkpoint) != SHA or digest(task_bundle) != TASK_SHA:
        raise ValueError(
            "This verification targets the archived final 15,000-update run and its frozen training code."
        )
    if (
        cfg["task"],
        cfg["actor_obs"],
        cfg["critic_obs"],
        cfg["actions"],
        cfg["max_iterations"],
    ) != ("go2_trot", 470, 204, 12, 15000):
        raise ValueError("Unexpected training configuration")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp, ZipFile(task_bundle) as z:
        module_path = Path(temp) / "original_actor_critic.py"
        module_path.write_bytes(z.read("rsl_rl/modules/actor_critic.py"))
        spec = importlib.util.spec_from_file_location("original_actor_critic", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        net = module.ActorCritic(470, 204, 12, **cfg["ppo"]["policy"]).cpu().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["iter"] == 15000 and state["optimizer_state_dict"]["state"]
    net.load_state_dict(state["model_state_dict"], strict=True)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return net


def test_inputs():
    rng = np.random.default_rng(15000)
    sensor = rng.normal(0, 0.6, (256, 10, 47)).astype(np.float32)
    phase = rng.uniform(0, 2 * np.pi, (256, 1)) + np.arange(10)[None, :] * 2 * np.pi * 0.02 / 0.5
    sensor[:, :, 0], sensor[:, :, 1] = np.sin(phase), np.cos(phase)
    sensor[:, :, 2] = rng.uniform(-1, 2, (256, 1))
    sensor[:8] = 0.0
    for i in range(8, 18):
        sensor[i, : i - 8] = 0.0
    return sensor.reshape(-1, 470)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["export", "compare-recorded"])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--task-bundle", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--probes", type=Path)
    p.add_argument("--trajectories", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    net = original_policy(args.checkpoint, args.config, args.task_bundle)
    actor = net.actor.eval()
    onnx_path = args.model_dir / "go2_trot_15000_actor.onnx"
    script_path = args.model_dir / "go2_trot_15000_actor.torchscript.pt"
    with torch.inference_mode():
        if args.mode == "export":
            import onnx

            if onnx_path.exists() or script_path.exists():
                raise FileExistsError("Use a new model directory")
            probes = test_inputs()
            xt = torch.from_numpy(probes)
            expected = net.act_inference(xt)
            script_buf = io.BytesIO()
            torch.jit.save(torch.jit.script(actor), script_buf)
            loaded = torch.jit.load(io.BytesIO(script_buf.getvalue()), map_location="cpu").eval()
            onnx_buf = io.BytesIO()
            scripted = loaded(xt)
            torch.testing.assert_close(expected, scripted, atol=1e-6, rtol=1e-6)
            torch.onnx.export(
                actor,
                xt[:1].clone(),
                onnx_buf,
                input_names=["observation"],
                output_names=["joint_action"],
                dynamic_axes={"observation": {0: "batch"}, "joint_action": {0: "batch"}},
                opset_version=17,
                dynamo=False,
                do_constant_folding=True,
            )
            model = onnx.load_model_from_string(onnx_buf.getvalue())
            onnx.checker.check_model(model, full_check=True)
            assert [op.op_type for op in model.graph.node] == [
                "Gemm",
                "Elu",
                "Gemm",
                "Elu",
                "Gemm",
                "Elu",
                "Gemm",
            ]
            script_path.write_bytes(script_buf.getvalue())
            onnx_path.write_bytes(onnx_buf.getvalue())
            np.savez_compressed(args.probes, inputs=probes, original=expected.numpy())
            result = {
                "checkpoint": str(args.checkpoint),
                "checkpoint_sha256": SHA,
                "task_bundle_sha256": TASK_SHA,
                "export_updates": 15000,
                "input": "[batch,470] float32",
                "output": "[batch,12] float32, raw deterministic joint actions",
                "architecture": [470, 512, 256, 128, 12],
                "activation": "ELU",
                "opset": 17,
                "torch": str(torch.__version__),
                "onnx": str(onnx.__version__),
                "actor_parameters": sum(x.numel() for x in actor.parameters()),
                "onnx_sha256": digest(onnx_path),
                "torchscript_sha256": digest(script_path),
                "torchscript_probe_max_abs_error": (expected - scripted).abs().max().item(),
                "n_probes": len(probes),
            }
        else:
            import onnx

            weights = {
                i.name: onnx.numpy_helper.to_array(i)
                for i in onnx.load_model_from_string(onnx_path.read_bytes()).graph.initializer
            }
            if set(weights) != set(actor.state_dict()):
                raise ValueError("Exported parameter names differ")
            for name, value in actor.state_dict().items():
                np.testing.assert_array_equal(weights[name], value.cpu().numpy())
            with np.load(args.trajectories, allow_pickle=False) as z:
                frame, actual = z["obs_frame"], z["raw_action"]
            scripted = torch.jit.load(
                io.BytesIO(script_path.read_bytes()), map_location="cpu"
            ).eval()
            max_err = max_ts = total = 0.0
            for trial, recorded in zip(frame, actual):
                hist = np.vstack((np.zeros((9, 47), np.float32), trial))
                windows = (
                    np.lib.stride_tricks.sliding_window_view(hist, (10, 47))[:, 0]
                    .reshape(-1, 470)
                    .copy()
                )
                xt = torch.from_numpy(np.clip(windows, -100, 100))
                expected = net.act_inference(xt).numpy()
                ts = scripted(xt).numpy()
                np.testing.assert_allclose(ts, expected, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(recorded, expected, rtol=0.0, atol=1e-4)
                err = np.abs(recorded - expected)
                max_err = max(max_err, float(err.max()))
                max_ts = max(max_ts, float(np.max(abs(ts - expected))))
                total += float(err.astype(np.float64).sum())
            result = {
                "reference": "original RSL-RL ActorCritic.act_inference",
                "n_trials": len(frame),
                "n_observations": int(actual.shape[0] * actual.shape[1]),
                "n_joint_outputs": int(actual.size),
                "onnx_max_abs_error": max_err,
                "onnx_mean_abs_error": total / actual.size,
                "torchscript_max_abs_error": max_ts,
                "onnx_atol": 1e-4,
                "onnx_rtol": 0.0,
                "joint_target_max_error_rad": 0.25 * max_err,
                "bit_identical_weight_tensors": len(weights),
                "all_passed": True,
            }
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
