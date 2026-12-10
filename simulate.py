from math import sin, tau
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco

class muj:
    def __init__(self, model_path: str):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
    def forward(self):
        mujoco.mj_forward(self.model, self.data)
        
    def set_initial_configuration(self, initial_angle: float, initial_pos: float):
        self.data.qpos[0] = initial_pos
        self.data.qpos[1] = initial_angle
        self.forward()

MODEL_PATH = Path(__file__).with_name("inverted_pendulum.xml")
FRAME_SKIP = 2  # as in Gymnasium InvertedPendulum: 2 x 0.02 s = 0.04 s per action

# PD: u = KP*theta + KD*theta_dot + KX*x + KV*x_dot
KP = 5.0
KD = 0.5
KX = 0.5
KV = 0.5
U_MAX = 3.0

def action(data):
    x, theta = data.qpos
    x_dot, theta_dot = data.qvel
    u = KP * theta + KD * theta_dot + KX * x + KV * x_dot
    return max(-U_MAX, min(U_MAX, u))

def simulate(initial_angle=0.05, initial_pos=0.0, samples=500):
    mj = muj(str(MODEL_PATH))
    mj.set_initial_configuration(initial_angle, initial_pos)

    for _ in range(samples):
        u = action(mj.data)
        mj.data.ctrl[0] = u
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(mj.model, mj.data)

        yield (
            float(mj.data.time),
            float(mj.data.qpos[0]),
            float(mj.data.qpos[1]),
            u,
            float(mj.data.qvel[0]),
            float(mj.data.qvel[1]),
        )


def visualize(initial_angle=0.05, initial_pos=0.0):
    import mujoco.viewer

    mj = muj(str(MODEL_PATH))
    mj.set_initial_configuration(initial_angle, initial_pos)

    def control(model, data):
        data.ctrl[0] = action(data)

    mujoco.set_mjcb_control(control)
    mujoco.viewer.launch(mj.model, mj.data)


if __name__ == "__main__":
    columns = list(zip(*simulate()))
    times = columns[0]
    labels = [
        "Cart pos [m]",
        "Pole angle [rad]",
        "Action",
        "Cart vel [m/s]",
        "Pole vel [rad/s]",
    ]

    fig, axes = plt.subplots(len(labels), 1, figsize=(10, 10), sharex=True)
    for ax, values, label in zip(axes, columns[1:], labels):
        ax.plot(times, values)
        ax.set_ylabel(label)
        ax.grid(True)
    axes[-1].set_xlabel("Time [s]")

    plt.tight_layout()
    plt.show()
