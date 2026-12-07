package neurogenesis.mc.scene;

import java.util.List;
import java.util.Locale;

import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.levelgen.presets.WorldPreset;
import org.jspecify.annotations.Nullable;

import neurogenesis.mc.proto.v1.Asset;
import neurogenesis.mc.proto.v1.Dimension;
import neurogenesis.mc.proto.v1.FoodConfig;
import neurogenesis.mc.proto.v1.GameMode;
import neurogenesis.mc.proto.v1.SceneConfig;
import neurogenesis.mc.proto.v1.SmellConfig;
import neurogenesis.mc.proto.v1.WorldRules;

/**
 * A validated {@link SceneConfig}. Everything that can be rejected is checked here, before the world is touched.
 *
 * @param arena     set for arena scenes
 * @param generated set for generated scenes
 */
public record SceneSpec(@Nullable ArenaSpec arena, @Nullable GeneratedSpec generated, Region region, WorldRules rules,
						GameType gameMode, List<Asset> assets, FoodConfig food, Identifier foodId, SmellConfig smell) {

	/** What a generated base depends on (with the region, it identifies a snapshot). */
	public record GeneratedSpec(long seed, Dimension dimension, ResourceKey<WorldPreset> preset, boolean structures) {
	}

	public static SceneSpec from(SceneConfig c, MinecraftServer server) {
		ArenaSpec arena = null;
		GeneratedSpec generated = null;
		Region region;
		if (c.getKindCase() == SceneConfig.KindCase.GENERATED) {
			var g = c.getGenerated();
			Identifier presetId = parseId(g.getPreset().isEmpty() ? "minecraft:normal" : g.getPreset(), "world preset");
			ResourceKey<WorldPreset> preset = ResourceKey.create(Registries.WORLD_PRESET, presetId);
			if (server.registryAccess().lookupOrThrow(Registries.WORLD_PRESET).get(preset).isEmpty()) {
				throw new IllegalArgumentException("unknown world preset " + presetId);
			}
			if (g.getDimension() == Dimension.UNRECOGNIZED) {
				throw new IllegalArgumentException("unknown dimension");
			}
			generated = new GeneratedSpec(g.getSeed(), g.getDimension(), preset, g.getStructures());
			var r = c.getRegion();
			region = Region.centered(r.getCenterX(), r.getCenterZ(),
				r.getSizeX() > 0 ? r.getSizeX() : 64, r.getSizeZ() > 0 ? r.getSizeZ() : 64);
		} else {
			arena = ArenaSpec.from(c.getArena());
			region = arena.region();
		}

		for (Asset asset : c.getAssetsList()) {
			AssetPlacer.validate(asset, server);
		}
		FoodConfig food = c.getFood();
		Identifier foodId = parseId(food.getId().isEmpty() ? "minecraft:apple" : food.getId(), "food");
		if (food.getKind() == FoodConfig.Kind.KIND_BLOCK) {
			BuiltInRegistries.BLOCK.getOptional(foodId).orElseThrow(() -> new IllegalArgumentException("unknown food block " + foodId));
		} else {
			BuiltInRegistries.ITEM.getOptional(foodId).orElseThrow(() -> new IllegalArgumentException("unknown food item " + foodId));
		}
		var rules = c.getRules();
		if (rules.hasTimeOfDay() && (rules.getTimeOfDay() < 0 || rules.getTimeOfDay() >= 24000)) {
			throw new IllegalArgumentException("time_of_day must be 0-23999");
		}
		return new SceneSpec(arena, generated, region, rules, gameType(c.getGameMode()), List.copyOf(c.getAssetsList()),
			food, foodId, c.getSmell());
	}

	public boolean isArena() {
		return arena != null;
	}

	public static GameType gameType(GameMode mode) {
		return switch (mode) {
			case GAME_MODE_ADVENTURE -> GameType.ADVENTURE;
			case GAME_MODE_CREATIVE -> GameType.CREATIVE;
			case GAME_MODE_SPECTATOR -> GameType.SPECTATOR;
			default -> GameType.SURVIVAL;
		};
	}

	public static String dimensionName(Dimension d) {
		return d.name().substring("DIMENSION_".length()).toLowerCase(Locale.ROOT);
	}

	static Identifier parseId(String id, String what) {
		Identifier parsed = Identifier.tryParse(id);
		if (parsed == null) {
			throw new IllegalArgumentException("invalid " + what + " id '" + id + "'");
		}
		return parsed;
	}
}
