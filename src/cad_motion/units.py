"""單位換算。設定檔用 mm、度、kg、N、N·mm；MuJoCo 用 SI。全專案只有這裡換算。"""

from math import pi

M = 1e-3                             # mm → m
RAD = pi / 180                       # 度 → rad
KG_M2 = 1e-6                         # kg·mm² → kg·m²
N_M = 1e-3                           # N·mm → N·m
ROT_DAMPING = 1e-3 * 180 / pi        # N·mm·s/度 → N·m·s/rad
LIN_DAMPING = 1e3                    # N·s/mm → N·s/m


def joint_to_si(kind: str, value: float) -> float:
    """關節值：revolute 度 → rad；slider mm → m。"""
    return value * (RAD if kind == "revolute" else M)


def joint_from_si(kind: str, value: float) -> float:
    return value / (RAD if kind == "revolute" else M)


def friction_to_si(kind: str, value: float) -> float:
    """關節摩擦：revolute N·mm → N·m；slider N → N。"""
    return value * (N_M if kind == "revolute" else 1.0)


def armature(damping: float, step: float) -> float:
    """阻尼很大、零件很輕（旋鈕）時，一步就煞停，迴路和齒比的約束跟不上會發散。補一點等效慣量：時間常數是半步，看不出差別。SI。"""
    return damping * step / 2


def damping_to_si(kind: str, value: float) -> float:
    return value * (ROT_DAMPING if kind == "revolute" else LIN_DAMPING)
