import dataclasses
from dataclasses import dataclass
GATE = 0
UP = 1
DOWN = 2
PARTS = (GATE, UP, DOWN)
PART_NAMES = {GATE: "gate", UP: "up", DOWN: "down"}

@dataclass(frozen=True,order=True)
class UnitId:
    layer: int
    expert: int
    part: int

@dataclass(frozen=True)
class ModelShape:
    layers: int
    experts: int
    top_k: int
    d_model: int
    d_ff: int
    dtype_bytes: int = 2
    # 四个计算属性
    # 获得单个FNN矩阵的参数个数
    @property
    def part_params(self) -> int:
        return self.d_model * self.d_ff
    # 矩阵占多少字节
    @property
    def part_bytes(self) -> int:
        return self.part_params * self.dtype_bytes
    # 单个专家占多少字节
    @property
    def expert_bytes(self) -> int:
        return self.part_bytes * 3
    # 全部专家占多少字节
    @property
    def total_expert_bytes(self) -> int:
        return self.expert_bytes * self.layers * self.experts


    # 把专家拆成单元列表
def expert_units(layer: int, expert: int, split: int) -> tuple[UnitId, ...]:
    if split == 1:
            return (UnitId(layer, expert, GATE),)
    if split == 3:
            return tuple(UnitId(layer, expert, p) for p in PARTS)
    raise ValueError(f"split只能取1或3")

def unit_bytes(unit: UnitId, shape: ModelShape, split: int) -> int:
    if split == 1:
        return shape.expert_bytes
    return shape.part_bytes