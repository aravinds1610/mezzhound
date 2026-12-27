"""Continue training the walking policy with the D1 arm on, in Isaac Sim 6.2 with Isaac Lab 3.0.0.  Run with training/train.sh.

Starts from go2-stairs-rl's policy (stairs25-v1-1500.pt). Robots, terrain, rewards and motors are set as in that policy's own training
(its configs/stairs25-v1.json on top of Isaac Lab 2.3.2's Go2 task, where 3.0.0 has other defaults). What is new:
- the robot carries the arm's weight (worlds/go2_d1_rigid.usd);
- every second robot practises what the policy is bad at: standing, stopping, starting and turning on the spot, with a new command
  every 2 to 7 s, or up to 14 s of standing. The others keep the old commands, so that stair climbing is not forgotten;
- things go wrong for all of them: pushes, tilted and moving starts, slippery and grippy feet, and an arm weight that is a little off.
Not in here: getting up after a fall. A fall ends the attempt; standing up again is a skill for a policy of its own."""
import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from isaaclab.app import add_launcher_args, launch_simulation

HERE = Path(__file__).resolve().parent
ROBOT = HERE.parent / "worlds/go2_d1_rigid.usd"
THEIRS = HERE / "env62/go2-stairs-rl"

ap = argparse.ArgumentParser()
ap.add_argument("--from-policy", type=Path, default=THEIRS / "checkpoints/stairs25-v1-1500.pt")
ap.add_argument("--resume", type=Path, help="a model_*.pt of an earlier run of this script, to continue it")
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--updates", type=int, default=10)
ap.add_argument("--num-envs", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--picture", action="store_true", help="don't train: let the policy walk for 6 s and save a picture of the busiest spot in --output")
add_launcher_args(ap)
args = ap.parse_args()
if not ROBOT.exists():
    sys.exit("run training/build_training_robot.py first")

from isaaclab.actuators import DCMotorCfg  # noqa: E402
from isaaclab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab_tasks.core.velocity import mdp  # noqa: E402
from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2RoughPPORunnerCfg  # noqa: E402
from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg  # noqa: E402
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg  # noqa: E402

PROFILE = json.loads((THEIRS / "configs/stairs25-v1.json").read_text())


def practising(env):
    """Which robots practise standing and turning: every second one."""
    return torch.arange(env.num_envs, device=env.device) % 2 == 1


class PracticeCommand(mdp.UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = ids[ids % 2 == 1]
        n = len(ids)
        rand = lambda: torch.rand(n, device=self.device)
        self.is_heading_env[ids] = False
        self.time_left[ids] = 2.0 + 5.0 * rand()
        kind = rand()                                        # 35% stand, 35% turn on the spot, 30% walk
        self.is_standing_env[ids] = kind < 0.35
        self.time_left[ids] += torch.where(kind < 0.35, 7.0 * rand(), 0.0)       # it also falls after standing for a while
        spot = (kind >= 0.35) & (kind < 0.70)
        side = torch.where(rand() < 0.5, -1.0, 1.0)
        turn = torch.stack([-0.1 * rand(), torch.zeros(n, device=self.device), side * (0.3 + 0.5 * rand())], 1)  # as run_sim.py turns
        self.vel_command_b[ids] = torch.where(spot[:, None], turn, self.vel_command_b[ids])


def terrain_levels(env, env_ids):
    """Harder or easier ground by distance walked, for the walking robots only: standing still must not count as failing."""
    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    ids = ids[(ids % 2 == 0) & (env.episode_length_buf[ids] > 0)]
    if len(ids):
        mdp.terrain_levels_vel(env, ids)
    return env.scene.terrain.terrain_levels[::2].float().mean()


def feet_stumble(env, sensor_cfg, ratio, min_force):
    """Feet pushed sideways into a step (as in go2-stairs-rl)."""
    f = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w.torch[:, sensor_cfg.body_ids]
    side = f[..., :2].norm(dim=-1)
    return ((side > min_force) & (side > ratio * f[..., 2].abs())).sum(dim=-1).float()


@configclass
class ArmEnvCfg(UnitreeGo2RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        p, r = PROFILE, self.rewards
        contact = lambda bodies: SceneEntityCfg("contact_forces", body_names=bodies)
        self.sim.physics = RoughPhysicsCfg().isaacsim_physx  # the same physics engine as run_sim.py
        self.sim.use_newton_actuators = False
        # robot and motors
        self.scene.robot.spawn.usd_path = str(ROBOT)
        self.scene.robot.actuators = {
            name: DCMotorCfg(joint_names_expr=g["joints"], effort_limit=g["effort_limit"], saturation_effort=g["effort_limit"], velocity_limit=g["velocity_limit"],
                             stiffness=p["actuators"]["stiffness"], damping=p["actuators"]["damping"], friction=0.0)
            for name, g in p["actuators"]["groups"].items()}
        # ground: mostly stairs
        t, g = p["terrain"], self.scene.terrain.terrain_generator
        assert set(t["proportions"]) == set(g.sub_terrains), sorted(g.sub_terrains)
        for name, share in t["proportions"].items():
            g.sub_terrains[name].proportion = share
            if "stairs" in name:
                g.sub_terrains[name].step_height_range, g.sub_terrains[name].step_width = tuple(t["stair_step_height_range_m"]), t["stair_step_width_m"]
        g.num_rows, g.num_cols, g.border_width, g.seed = t["num_rows"], t["num_cols"], t["border_width_m"], args.seed
        self.scene.terrain.visual_material = None
        self.scene.sky_light.spawn.texture_file = None
        self.curriculum.terrain_levels.func = terrain_levels
        # commands
        c = self.commands.base_velocity
        c.class_type, c.debug_vis = PracticeCommand, False
        for name, limits in p["commands"].items():
            setattr(c.ranges, name, tuple(limits))
        # what can go wrong
        e = self.events
        e.physics_material.params.update(static_friction_range=(0.5, 1.1), dynamic_friction_range=(0.4, 0.9), make_consistent=True)
        e.add_base_mass.params.update(mass_distribution_params=(-0.5, 1.0), operation="add", distribution="uniform")   # the arm is in the model
        e.base_com.params["com_range"] = {"x": (-0.03, 0.03), "y": (-0.02, 0.02), "z": (-0.02, 0.02)}
        e.reset_robot_joints.params["position_range"] = (0.8, 1.2)
        e.reset_base.params["pose_range"].update(roll=(-0.2, 0.2), pitch=(-0.2, 0.2))    # and Isaac Lab's own +-0.5 m/s, +-0.5 rad/s
        e.push_robot.interval_range_s = (6.0, 12.0)
        e.push_robot.params["velocity_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5)}
        # rewards and endings
        w = p["rewards"]
        r.base_height_l2, r.action_rate_l2.weight = None, -0.01
        r.feet_air_time.weight = w["feet_air_time_weight"]
        r.undesired_contacts = RewardTermCfg(func=mdp.undesired_contacts, weight=w["leg_contact"]["weight"],
                                             params={"sensor_cfg": contact(w["leg_contact"]["bodies"]), "threshold": w["leg_contact"]["threshold_N"]})
        s = w["feet_stumble"]
        r.feet_stumble = RewardTermCfg(func=feet_stumble, weight=s["weight"], params={
            "sensor_cfg": contact(".*_foot"), "ratio": s["horizontal_to_vertical_ratio"], "min_force": s["min_horizontal_force_N"]})
        self.terminations.head_contact = TerminationTermCfg(func=mdp.illegal_contact, params={"sensor_cfg": contact("Head_.*"), "threshold": 1.0})


def load_policy(runner, path):
    """Put the weights of an older rsl-rl checkpoint into the new actor and critic, and check that they give the same answers."""
    old = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    for name, model in (("actor", runner.alg.actor), ("critic", runner.alg.critic)):
        new, left = model.state_dict(), {k: v for k, v in old.items() if k.startswith(name + ".") or (k == "std" and name == "actor")}
        for key, value in new.items():
            tail = "std" if "std" in key else name + "." + ".".join(key.split(".")[-2:])
            assert left[tail].shape == value.shape, (key, tail)
            new[key] = left.pop(tail)
        assert not left, f"unused weights: {list(left)}"
        model.load_state_dict(new)
        x = h = torch.randn(4, 235)
        for i in (0, 2, 4, 6):
            h = h @ old[f"{name}.{i}.weight"].T + old[f"{name}.{i}.bias"]
            h = torch.nn.functional.elu(h) if i < 6 else h
        with torch.no_grad():
            assert torch.allclose(model.mlp(x.to(runner.device)).cpu(), h, atol=1e-3), f"{name} gives other answers than the original"
    print("[train] loaded", path.name, "and its answers are the same", flush=True)


def picture(env, runner):
    """Let the robots walk for 6 s, then photograph the spot where most of them are together."""
    from PIL import Image
    policy, wrapped = runner.get_inference_policy(device=env.device), runner.env
    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(300):
            obs = wrapped.step(policy(obs))[0]
    at = env.scene["robot"].data.root_pos_w.torch
    spot = at[(torch.cdist(at[:, :2], at[:, :2]) < 5.0).sum(1).argmax()].tolist()
    view = env.sim.visualizers[0]
    view.set_camera_view((spot[0] - 5.0, spot[1] - 5.0, spot[2] + 3.5), tuple(spot))
    for _ in range(30):                                      # the first frames are black or grainy
        frame = view.render_rgb_array()
    assert frame.std() > 5, "the picture is empty"
    Image.fromarray(frame).save(args.output / "picture.png")
    print("[train] PASS picture saved,", args.resume or args.from_policy, flush=True)


def main():
    cfg, agent = ArmEnvCfg(), UnitreeGo2RoughPPORunnerCfg()
    cfg.scene.num_envs, cfg.seed, agent.seed = args.num_envs, args.seed, args.seed
    if args.device:
        cfg.sim.device = agent.device = args.device
    agent.max_iterations, agent.logger, agent.algorithm.learning_rate = args.updates, "tensorboard", PROFILE["ppo"]["public_init_learning_rate"]
    args.output.mkdir(parents=True)
    if args.picture:
        args.enable_cameras = True
        from isaaclab_visualizers.kit import KitVisualizerCfg
        cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=True, enable_markers=False, enable_live_plots=False)]
    with launch_simulation(cfg, args):
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
        agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
        env = ManagerBasedRLEnv(cfg)
        runner = create_rsl_rl_runner(RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions), agent, log_dir=str(args.output))
        if args.resume:
            runner.load(str(args.resume), map_location=agent.device)
            print("[train] continuing", args.resume, "at update", runner.current_learning_iteration, flush=True)
        else:
            load_policy(runner, args.from_policy)
        robot = env.scene["robot"]
        kg, com = robot.data.body_mass.torch.sum(1), robot.data.body_com_pose_b.torch[:, robot.body_names.index("base"), :3]
        print(f"[train] robots weigh {kg.min():.1f} to {kg.max():.1f} kg, base centre of mass from", [round(v, 3) for v in com.amin(0).tolist()],
              "to", [round(v, 3) for v in com.amax(0).tolist()], "m, joints", robot.joint_names, flush=True)
        assert env.observation_manager.group_obs_dim["policy"][0] == 235
        if args.picture:
            picture(env, runner)
            env.close()
            return
        begin = time.time()
        runner.learn(num_learning_iterations=args.updates, init_at_random_ep_len=True)
        print(f"[train] DONE {args.updates} updates in {time.time() - begin:.0f} s", flush=True)
        env.close()


main()
