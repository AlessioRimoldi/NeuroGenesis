from neurogenesis.mc.v1 import common_pb2 as _common_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Dimension(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DIMENSION_OVERWORLD: _ClassVar[Dimension]
    DIMENSION_NETHER: _ClassVar[Dimension]
    DIMENSION_END: _ClassVar[Dimension]

class Difficulty(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DIFFICULTY_NORMAL: _ClassVar[Difficulty]
    DIFFICULTY_PEACEFUL: _ClassVar[Difficulty]
    DIFFICULTY_EASY: _ClassVar[Difficulty]
    DIFFICULTY_HARD: _ClassVar[Difficulty]

class Weather(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    WEATHER_CLEAR: _ClassVar[Weather]
    WEATHER_RAIN: _ClassVar[Weather]
    WEATHER_THUNDER: _ClassVar[Weather]

class Rotation(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ROTATION_NONE: _ClassVar[Rotation]
    ROTATION_CLOCKWISE_90: _ClassVar[Rotation]
    ROTATION_180: _ClassVar[Rotation]
    ROTATION_COUNTERCLOCKWISE_90: _ClassVar[Rotation]
    ROTATION_RANDOM: _ClassVar[Rotation]

class GameMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    GAME_MODE_SURVIVAL: _ClassVar[GameMode]
    GAME_MODE_ADVENTURE: _ClassVar[GameMode]
    GAME_MODE_CREATIVE: _ClassVar[GameMode]
    GAME_MODE_SPECTATOR: _ClassVar[GameMode]

class RecipeUnlock(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RECIPES_ALL: _ClassVar[RecipeUnlock]
    RECIPES_VANILLA: _ClassVar[RecipeUnlock]
DIMENSION_OVERWORLD: Dimension
DIMENSION_NETHER: Dimension
DIMENSION_END: Dimension
DIFFICULTY_NORMAL: Difficulty
DIFFICULTY_PEACEFUL: Difficulty
DIFFICULTY_EASY: Difficulty
DIFFICULTY_HARD: Difficulty
WEATHER_CLEAR: Weather
WEATHER_RAIN: Weather
WEATHER_THUNDER: Weather
ROTATION_NONE: Rotation
ROTATION_CLOCKWISE_90: Rotation
ROTATION_180: Rotation
ROTATION_COUNTERCLOCKWISE_90: Rotation
ROTATION_RANDOM: Rotation
GAME_MODE_SURVIVAL: GameMode
GAME_MODE_ADVENTURE: GameMode
GAME_MODE_CREATIVE: GameMode
GAME_MODE_SPECTATOR: GameMode
RECIPES_ALL: RecipeUnlock
RECIPES_VANILLA: RecipeUnlock

class SceneConfig(_message.Message):
    __slots__ = ("arena", "generated", "region", "rules", "game_mode", "assets", "food", "smell")
    ARENA_FIELD_NUMBER: _ClassVar[int]
    GENERATED_FIELD_NUMBER: _ClassVar[int]
    REGION_FIELD_NUMBER: _ClassVar[int]
    RULES_FIELD_NUMBER: _ClassVar[int]
    GAME_MODE_FIELD_NUMBER: _ClassVar[int]
    ASSETS_FIELD_NUMBER: _ClassVar[int]
    FOOD_FIELD_NUMBER: _ClassVar[int]
    SMELL_FIELD_NUMBER: _ClassVar[int]
    arena: ArenaScene
    generated: GeneratedScene
    region: Region
    rules: WorldRules
    game_mode: GameMode
    assets: _containers.RepeatedCompositeFieldContainer[Asset]
    food: FoodConfig
    smell: SmellConfig
    def __init__(self, arena: _Optional[_Union[ArenaScene, _Mapping]] = ..., generated: _Optional[_Union[GeneratedScene, _Mapping]] = ..., region: _Optional[_Union[Region, _Mapping]] = ..., rules: _Optional[_Union[WorldRules, _Mapping]] = ..., game_mode: _Optional[_Union[GameMode, str]] = ..., assets: _Optional[_Iterable[_Union[Asset, _Mapping]]] = ..., food: _Optional[_Union[FoodConfig, _Mapping]] = ..., smell: _Optional[_Union[SmellConfig, _Mapping]] = ...) -> None: ...

class ArenaScene(_message.Message):
    __slots__ = ("size_x", "size_z", "wall_height", "floor_block", "wall_block")
    SIZE_X_FIELD_NUMBER: _ClassVar[int]
    SIZE_Z_FIELD_NUMBER: _ClassVar[int]
    WALL_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    FLOOR_BLOCK_FIELD_NUMBER: _ClassVar[int]
    WALL_BLOCK_FIELD_NUMBER: _ClassVar[int]
    size_x: int
    size_z: int
    wall_height: int
    floor_block: str
    wall_block: str
    def __init__(self, size_x: _Optional[int] = ..., size_z: _Optional[int] = ..., wall_height: _Optional[int] = ..., floor_block: _Optional[str] = ..., wall_block: _Optional[str] = ...) -> None: ...

class GeneratedScene(_message.Message):
    __slots__ = ("seed", "dimension", "preset", "structures")
    SEED_FIELD_NUMBER: _ClassVar[int]
    DIMENSION_FIELD_NUMBER: _ClassVar[int]
    PRESET_FIELD_NUMBER: _ClassVar[int]
    STRUCTURES_FIELD_NUMBER: _ClassVar[int]
    seed: int
    dimension: Dimension
    preset: str
    structures: bool
    def __init__(self, seed: _Optional[int] = ..., dimension: _Optional[_Union[Dimension, str]] = ..., preset: _Optional[str] = ..., structures: _Optional[bool] = ...) -> None: ...

class Region(_message.Message):
    __slots__ = ("center_x", "center_z", "size_x", "size_z")
    CENTER_X_FIELD_NUMBER: _ClassVar[int]
    CENTER_Z_FIELD_NUMBER: _ClassVar[int]
    SIZE_X_FIELD_NUMBER: _ClassVar[int]
    SIZE_Z_FIELD_NUMBER: _ClassVar[int]
    center_x: int
    center_z: int
    size_x: int
    size_z: int
    def __init__(self, center_x: _Optional[int] = ..., center_z: _Optional[int] = ..., size_x: _Optional[int] = ..., size_z: _Optional[int] = ...) -> None: ...

class WorldRules(_message.Message):
    __slots__ = ("time_of_day", "daylight_cycle", "weather", "weather_cycle", "spawn_mobs", "difficulty")
    TIME_OF_DAY_FIELD_NUMBER: _ClassVar[int]
    DAYLIGHT_CYCLE_FIELD_NUMBER: _ClassVar[int]
    WEATHER_FIELD_NUMBER: _ClassVar[int]
    WEATHER_CYCLE_FIELD_NUMBER: _ClassVar[int]
    SPAWN_MOBS_FIELD_NUMBER: _ClassVar[int]
    DIFFICULTY_FIELD_NUMBER: _ClassVar[int]
    time_of_day: int
    daylight_cycle: bool
    weather: Weather
    weather_cycle: bool
    spawn_mobs: bool
    difficulty: Difficulty
    def __init__(self, time_of_day: _Optional[int] = ..., daylight_cycle: _Optional[bool] = ..., weather: _Optional[_Union[Weather, str]] = ..., weather_cycle: _Optional[bool] = ..., spawn_mobs: _Optional[bool] = ..., difficulty: _Optional[_Union[Difficulty, str]] = ...) -> None: ...

class Asset(_message.Message):
    __slots__ = ("box", "feature", "structure", "template", "entity", "placement")
    BOX_FIELD_NUMBER: _ClassVar[int]
    FEATURE_FIELD_NUMBER: _ClassVar[int]
    STRUCTURE_FIELD_NUMBER: _ClassVar[int]
    TEMPLATE_FIELD_NUMBER: _ClassVar[int]
    ENTITY_FIELD_NUMBER: _ClassVar[int]
    PLACEMENT_FIELD_NUMBER: _ClassVar[int]
    box: BoxAsset
    feature: FeatureAsset
    structure: StructureAsset
    template: TemplateAsset
    entity: EntityAsset
    placement: Placement
    def __init__(self, box: _Optional[_Union[BoxAsset, _Mapping]] = ..., feature: _Optional[_Union[FeatureAsset, _Mapping]] = ..., structure: _Optional[_Union[StructureAsset, _Mapping]] = ..., template: _Optional[_Union[TemplateAsset, _Mapping]] = ..., entity: _Optional[_Union[EntityAsset, _Mapping]] = ..., placement: _Optional[_Union[Placement, _Mapping]] = ...) -> None: ...

class BoxAsset(_message.Message):
    __slots__ = ("block", "size", "hollow")
    BLOCK_FIELD_NUMBER: _ClassVar[int]
    SIZE_FIELD_NUMBER: _ClassVar[int]
    HOLLOW_FIELD_NUMBER: _ClassVar[int]
    block: str
    size: _common_pb2.Vec3i
    hollow: bool
    def __init__(self, block: _Optional[str] = ..., size: _Optional[_Union[_common_pb2.Vec3i, _Mapping]] = ..., hollow: _Optional[bool] = ...) -> None: ...

class FeatureAsset(_message.Message):
    __slots__ = ("id",)
    ID_FIELD_NUMBER: _ClassVar[int]
    id: str
    def __init__(self, id: _Optional[str] = ...) -> None: ...

class StructureAsset(_message.Message):
    __slots__ = ("id",)
    ID_FIELD_NUMBER: _ClassVar[int]
    id: str
    def __init__(self, id: _Optional[str] = ...) -> None: ...

class TemplateAsset(_message.Message):
    __slots__ = ("id", "rotation")
    ID_FIELD_NUMBER: _ClassVar[int]
    ROTATION_FIELD_NUMBER: _ClassVar[int]
    id: str
    rotation: Rotation
    def __init__(self, id: _Optional[str] = ..., rotation: _Optional[_Union[Rotation, str]] = ...) -> None: ...

class EntityAsset(_message.Message):
    __slots__ = ("id",)
    ID_FIELD_NUMBER: _ClassVar[int]
    id: str
    def __init__(self, id: _Optional[str] = ...) -> None: ...

class Placement(_message.Message):
    __slots__ = ("at", "on_surface", "count", "min_dist")
    AT_FIELD_NUMBER: _ClassVar[int]
    ON_SURFACE_FIELD_NUMBER: _ClassVar[int]
    COUNT_FIELD_NUMBER: _ClassVar[int]
    MIN_DIST_FIELD_NUMBER: _ClassVar[int]
    at: _common_pb2.Vec3d
    on_surface: bool
    count: int
    min_dist: float
    def __init__(self, at: _Optional[_Union[_common_pb2.Vec3d, _Mapping]] = ..., on_surface: _Optional[bool] = ..., count: _Optional[int] = ..., min_dist: _Optional[float] = ...) -> None: ...

class FoodConfig(_message.Message):
    __slots__ = ("kind", "id", "count", "min_dist", "respawn", "respawn_delay")
    class Kind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        KIND_ITEM: _ClassVar[FoodConfig.Kind]
        KIND_BLOCK: _ClassVar[FoodConfig.Kind]
    KIND_ITEM: FoodConfig.Kind
    KIND_BLOCK: FoodConfig.Kind
    KIND_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    COUNT_FIELD_NUMBER: _ClassVar[int]
    MIN_DIST_FIELD_NUMBER: _ClassVar[int]
    RESPAWN_FIELD_NUMBER: _ClassVar[int]
    RESPAWN_DELAY_FIELD_NUMBER: _ClassVar[int]
    kind: FoodConfig.Kind
    id: str
    count: int
    min_dist: float
    respawn: bool
    respawn_delay: int
    def __init__(self, kind: _Optional[_Union[FoodConfig.Kind, str]] = ..., id: _Optional[str] = ..., count: _Optional[int] = ..., min_dist: _Optional[float] = ..., respawn: _Optional[bool] = ..., respawn_delay: _Optional[int] = ...) -> None: ...

class SmellConfig(_message.Message):
    __slots__ = ("enabled", "diffusion", "decay", "emission", "prewarm_ticks", "antenna_lateral", "antenna_forward", "decay_length", "band_height")
    ENABLED_FIELD_NUMBER: _ClassVar[int]
    DIFFUSION_FIELD_NUMBER: _ClassVar[int]
    DECAY_FIELD_NUMBER: _ClassVar[int]
    EMISSION_FIELD_NUMBER: _ClassVar[int]
    PREWARM_TICKS_FIELD_NUMBER: _ClassVar[int]
    ANTENNA_LATERAL_FIELD_NUMBER: _ClassVar[int]
    ANTENNA_FORWARD_FIELD_NUMBER: _ClassVar[int]
    DECAY_LENGTH_FIELD_NUMBER: _ClassVar[int]
    BAND_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    enabled: bool
    diffusion: float
    decay: float
    emission: float
    prewarm_ticks: int
    antenna_lateral: float
    antenna_forward: float
    decay_length: float
    band_height: int
    def __init__(self, enabled: _Optional[bool] = ..., diffusion: _Optional[float] = ..., decay: _Optional[float] = ..., emission: _Optional[float] = ..., prewarm_ticks: _Optional[int] = ..., antenna_lateral: _Optional[float] = ..., antenna_forward: _Optional[float] = ..., decay_length: _Optional[float] = ..., band_height: _Optional[int] = ...) -> None: ...

class AgentConfig(_message.Message):
    __slots__ = ("name", "spawn_pos", "spawn_yaw", "game_mode", "health", "food", "inventory", "respawn_on_death", "recipes", "on_surface")
    NAME_FIELD_NUMBER: _ClassVar[int]
    SPAWN_POS_FIELD_NUMBER: _ClassVar[int]
    SPAWN_YAW_FIELD_NUMBER: _ClassVar[int]
    GAME_MODE_FIELD_NUMBER: _ClassVar[int]
    HEALTH_FIELD_NUMBER: _ClassVar[int]
    FOOD_FIELD_NUMBER: _ClassVar[int]
    INVENTORY_FIELD_NUMBER: _ClassVar[int]
    RESPAWN_ON_DEATH_FIELD_NUMBER: _ClassVar[int]
    RECIPES_FIELD_NUMBER: _ClassVar[int]
    ON_SURFACE_FIELD_NUMBER: _ClassVar[int]
    name: str
    spawn_pos: _common_pb2.Vec3d
    spawn_yaw: float
    game_mode: GameMode
    health: float
    food: int
    inventory: _containers.RepeatedCompositeFieldContainer[_common_pb2.ItemStack]
    respawn_on_death: bool
    recipes: RecipeUnlock
    on_surface: bool
    def __init__(self, name: _Optional[str] = ..., spawn_pos: _Optional[_Union[_common_pb2.Vec3d, _Mapping]] = ..., spawn_yaw: _Optional[float] = ..., game_mode: _Optional[_Union[GameMode, str]] = ..., health: _Optional[float] = ..., food: _Optional[int] = ..., inventory: _Optional[_Iterable[_Union[_common_pb2.ItemStack, _Mapping]]] = ..., respawn_on_death: _Optional[bool] = ..., recipes: _Optional[_Union[RecipeUnlock, str]] = ..., on_surface: _Optional[bool] = ...) -> None: ...
