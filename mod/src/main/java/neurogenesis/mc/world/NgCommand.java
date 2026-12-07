package neurogenesis.mc.world;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.DoubleArgumentType;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.mojang.brigadier.context.CommandContext;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.SharedSuggestionProvider;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.portal.TeleportTransition;
import net.minecraft.world.phys.Vec3;
import org.jspecify.annotations.Nullable;

import neurogenesis.mc.NeuroGenesisMod;
import neurogenesis.mc.agent.AgentPlayer;
import neurogenesis.mc.scene.SceneManager;
import neurogenesis.mc.scene.SpawnFinder;
import neurogenesis.mc.sim.EpisodeManager;
import neurogenesis.mc.sim.Lockstep;

/**
 * Debug commands (op level 2):
 * <ul>
 *   <li>{@code /ng status} — session, episode, agents and pace</li>
 *   <li>{@code /ng pace} / {@code /ng pace <ticksPerSecond>} — limit lockstep speed (20 = real time, 0 = unlimited)</li>
 *   <li>{@code /ng watch} — go to the current scene (it runs in its own level), above the middle of its region</li>
 *   <li>{@code /ng watch <agent>} — go to an agent and, as a spectator, look through its eyes</li>
 * </ul>
 */
public final class NgCommand {
	private NgCommand() {
	}

	public static void register(CommandDispatcher<CommandSourceStack> dispatcher) {
		dispatcher.register(Commands.literal("ng")
			.requires(Commands.hasPermission(Commands.LEVEL_GAMEMASTERS))
			.then(Commands.literal("status").executes(NgCommand::status))
			.then(Commands.literal("watch")
				.executes(c -> watch(c, null))
				.then(Commands.argument("agent", StringArgumentType.word())
					.suggests((c, b) -> {
						EpisodeManager em = NeuroGenesisMod.episodesFor(c.getSource().getServer());
						return SharedSuggestionProvider.suggest(em == null ? java.util.List.of()
							: em.agents().agents().stream().map(a -> a.getGameProfile().name()).toList(), b);
					})
					.executes(c -> watch(c, StringArgumentType.getString(c, "agent")))))
			.then(Commands.literal("pace")
				.executes(NgCommand::queryPace)
				.then(Commands.argument("ticksPerSecond", DoubleArgumentType.doubleArg(0.0, 10_000.0))
					.executes(c -> setPace(c, DoubleArgumentType.getDouble(c, "ticksPerSecond"))))));
	}

	private static int status(CommandContext<CommandSourceStack> c) {
		CommandSourceStack source = c.getSource();
		Lockstep lockstep = NeuroGenesisMod.lockstepFor(source.getServer());
		EpisodeManager episodes = NeuroGenesisMod.episodesFor(source.getServer());
		if (lockstep == null || episodes == null) {
			source.sendFailure(Component.literal("NeuroGenesis control is disabled on this server"));
			return 0;
		}
		StringBuilder agents = new StringBuilder();
		for (AgentPlayer agent : episodes.agents().agents()) {
			if (!agents.isEmpty()) {
				agents.append(", ");
			}
			agents.append(agent.getGameProfile().name()).append(agent.isTerminated() ? " (dead)" : "");
		}
		SceneManager.Prepared scene = episodes.scene();
		String sceneText = scene == null ? "-" : String.format("%s, region x %d..%d z %d..%d",
			scene.level().dimension().identifier(), scene.region().minX(), scene.region().maxX() - 1,
			scene.region().minZ(), scene.region().maxZ() - 1);
		String text = String.format("Session: %s | episode: %s | episode tick: %d | pace: %s | scene: %s | agents (%d): %s",
			lockstep.hasSession() ? "connected" : "none",
			episodes.isReady() ? "running" : "not started",
			episodes.episodeTick(),
			paceText(lockstep.pace()),
			sceneText,
			episodes.agents().agents().size(),
			agents.isEmpty() ? "-" : agents);
		source.sendSuccess(() -> Component.literal(text), false);
		return 1;
	}

	private static int watch(CommandContext<CommandSourceStack> c, @Nullable String agentName) throws CommandSyntaxException {
		CommandSourceStack source = c.getSource();
		ServerPlayer player = source.getPlayerOrException();
		EpisodeManager episodes = NeuroGenesisMod.episodesFor(source.getServer());
		SceneManager.Prepared scene = episodes == null ? null : episodes.scene();
		if (scene == null) {
			source.sendFailure(Component.literal("No scene yet: start an episode from Python first"));
			return 0;
		}
		if (agentName == null) {
			ServerLevel level = scene.level();
			int x = (int) Math.floor(scene.region().centerX()), z = (int) Math.floor(scene.region().centerZ());
			Vec3 pos = new Vec3(x + 0.5, SpawnFinder.surfaceY(level, x, z) + 12, z + 0.5);
			player.teleport(new TeleportTransition(level, pos, Vec3.ZERO, player.getYRot(), 60.0F, TeleportTransition.DO_NOTHING));
			source.sendSuccess(() -> Component.literal("Watching " + level.dimension().identifier()), false);
			return 1;
		}
		AgentPlayer agent = episodes.agents().agents().stream()
			.filter(a -> a.getGameProfile().name().equals(agentName)).findFirst().orElse(null);
		if (agent == null) {
			source.sendFailure(Component.literal("No agent named " + agentName));
			return 0;
		}
		player.teleport(new TeleportTransition(agent.level(), agent.position(), Vec3.ZERO, agent.getYRot(), agent.getXRot(),
			TeleportTransition.DO_NOTHING));
		if (player.gameMode() == GameType.SPECTATOR) {
			player.setCamera(agent);
		}
		source.sendSuccess(() -> Component.literal("Watching " + agentName), false);
		return 1;
	}

	private static int queryPace(CommandContext<CommandSourceStack> c) {
		Lockstep lockstep = NeuroGenesisMod.lockstepFor(c.getSource().getServer());
		if (lockstep == null) {
			c.getSource().sendFailure(Component.literal("NeuroGenesis control is disabled on this server"));
			return 0;
		}
		c.getSource().sendSuccess(() -> Component.literal("Lockstep pace: " + paceText(lockstep.pace())), false);
		return 1;
	}

	private static int setPace(CommandContext<CommandSourceStack> c, double tps) {
		Lockstep lockstep = NeuroGenesisMod.lockstepFor(c.getSource().getServer());
		if (lockstep == null) {
			c.getSource().sendFailure(Component.literal("NeuroGenesis control is disabled on this server"));
			return 0;
		}
		lockstep.setPace(tps);
		c.getSource().sendSuccess(() -> Component.literal("Lockstep pace set to " + paceText(tps)), true);
		return 1;
	}

	private static String paceText(double tps) {
		return tps <= 0 ? "unlimited" : String.format("%.4g ticks/s", tps);
	}
}
