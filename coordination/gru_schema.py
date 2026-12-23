"""Versioned, label-safe constants for Task 3 recorder and dataset fields."""
from enum import IntEnum


SCHEMA_VERSION = "task3-world-model-v1"
OBJECT_TYPE_FIELD = "object_type"


class ObjectType(IntEnum):
    INVALID_OR_UNKNOWN = 0
    PEER_UAV = 1
    SCRIPTED_OBSTACLE = 2


class AssignmentReason(IntEnum):
    NO_SUPPRESSION = 0
    DELAYED_START = 1
    RETURNING = 2
    NO_TARGET = 3
    TARGET_ALREADY_COMPLETED = 4
    NO_NEW_DECISION = 5
    RUNNER_RETURN_TO_BASE = 6
    NOT_CALLED = 7
    UNKNOWN = 8


OBJECT_TYPE_NAMES = {int(value): value.name.lower() for value in ObjectType}
ASSIGNMENT_REASON_NAMES = {int(value): value.name.lower() for value in AssignmentReason}
INTENT_STATE_CODES = {
    "not_decided": 0,
    "station": 1,
    "returning": 2,
    "no_target": 3,
    "target_completed": 4,
    "retained_target": 5,
}
NO_STATION = -1
NO_DECISION = -2
