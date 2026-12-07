from enum import Enum


class AINodesVideoModel(str, Enum):
    MINIMAX_H3 = "minimax-h3"
    HYPERFLOW_H3 = "hyperflow-h3"
    HYPERFLOW_H3_FLASH = "hyperflow-h3-flash"
