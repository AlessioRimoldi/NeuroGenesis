package neurogenesis.mc.scene;

import net.minecraft.network.protocol.game.ClientboundChangeDifficultyPacket;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.Difficulty;
import net.minecraft.world.level.gamerules.GameRule;
import net.minecraft.world.level.gamerules.GameRules;
import net.minecraft.world.level.saveddata.WeatherData;
import xyz.nucleoid.fantasy.RuntimeLevelConfig;

import neurogenesis.mc.proto.v1.WorldRules;

/** Applies a scene's {@link WorldRules} to its level (game rules and clock are per level; weather is server-wide). */
final class SceneRules {
	private SceneRules() {
	}

	static void apply(ServerLevel level, RuntimeLevelConfig config, WorldRules rules) {
		MinecraftServer server = level.getServer();
		GameRules g = level.getGameRules();
		set(g, GameRules.ADVANCE_TIME, rules.getDaylightCycle(), server);
		set(g, GameRules.ADVANCE_WEATHER, rules.getWeatherCycle(), server);
		boolean mobs = rules.getSpawnMobs();
		set(g, GameRules.SPAWN_MOBS, mobs, server);
		set(g, GameRules.SPAWN_MONSTERS, mobs, server);
		set(g, GameRules.SPAWN_PATROLS, mobs, server);
		set(g, GameRules.SPAWN_PHANTOMS, mobs, server);
		set(g, GameRules.SPAWN_WANDERING_TRADERS, mobs, server);
		set(g, GameRules.SPAWN_WARDENS, mobs, server);
		// Quiet chat and instant respawn, as in the lobby (world/WorldSetup).
		set(g, GameRules.SHOW_DEATH_MESSAGES, false, server);
		set(g, GameRules.SHOW_ADVANCEMENT_MESSAGES, false, server);
		set(g, GameRules.IMMEDIATE_RESPAWN, true, server);

		Difficulty difficulty = switch (rules.getDifficulty()) {
			case DIFFICULTY_PEACEFUL -> Difficulty.PEACEFUL;
			case DIFFICULTY_EASY -> Difficulty.EASY;
			case DIFFICULTY_HARD -> Difficulty.HARD;
			default -> Difficulty.NORMAL;
		};
		if (config.getDifficulty() != difficulty) {
			config.setDifficulty(difficulty);
			var packet = new ClientboundChangeDifficultyPacket(difficulty, false);
			level.players().forEach(p -> p.connection.send(packet));
		}

		int time = rules.hasTimeOfDay() ? rules.getTimeOfDay() : 6000;
		level.dimensionType().defaultClock().ifPresent(clock -> level.clockManager().setTotalTicks(clock, time));

		WeatherData weather = level.getWeatherData();
		boolean rain = rules.getWeather() != neurogenesis.mc.proto.v1.Weather.WEATHER_CLEAR;
		boolean thunder = rules.getWeather() == neurogenesis.mc.proto.v1.Weather.WEATHER_THUNDER;
		weather.setClearWeatherTime(rain ? 0 : 6000);
		weather.setRaining(rain);
		weather.setRainTime(rain ? 6000 : 0);
		weather.setThundering(thunder);
		weather.setThunderTime(thunder ? 6000 : 0);
		level.setRainLevel(rain ? 1.0F : 0.0F);
		level.setThunderLevel(thunder ? 1.0F : 0.0F);
	}

	private static <T> void set(GameRules rules, GameRule<T> rule, T value, MinecraftServer server) {
		if (!value.equals(rules.get(rule))) {
			rules.set(rule, value, server);
		}
	}
}
