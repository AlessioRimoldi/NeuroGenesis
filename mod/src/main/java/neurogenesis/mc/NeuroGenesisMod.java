package neurogenesis.mc;

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import neurogenesis.mc.net.ControlServer;
import neurogenesis.mc.sim.EpisodeManager;
import neurogenesis.mc.sim.Lockstep;
import neurogenesis.mc.world.NgCommand;

/** Common entrypoint: runs on the dedicated server and (in M2) inside a client's integrated server. */
public class NeuroGenesisMod implements ModInitializer {
	public static final String MOD_ID = "neurogenesis";
	public static final int PROTOCOL_VERSION = 3;
	public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

	private static volatile @Nullable Lockstep lockstep;
	private static volatile @Nullable ControlServer controlServer;
	private static volatile @Nullable EpisodeManager episodes;

	@Override
	public void onInitialize() {
		Config config = Config.load();
		LOGGER.info("NeuroGenesis initialising (control {}, port {})", config.controlEnabled() ? "on" : "off", config.port());

		ServerLifecycleEvents.SERVER_STARTED.register(server -> {
			if (!config.controlEnabled()) {
				return;
			}
			EpisodeManager em = new EpisodeManager(server);
			episodes = em;
			Lockstep ls = new Lockstep(server, em);
			ls.setPace(config.pace());
			lockstep = ls;
			ControlServer cs = new ControlServer(config, ls);
			controlServer = cs;
			cs.start();
		});
		ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
			ControlServer cs = controlServer;
			if (cs != null) {
				cs.stop();
			}
			controlServer = null;
			lockstep = null;
			episodes = null;
		});
		CommandRegistrationCallback.EVENT.register((dispatcher, context, selection) -> NgCommand.register(dispatcher));
		ServerLifecycleEvents.END_DATA_PACK_RELOAD.register((server, resources, success) -> {
			EpisodeManager em = episodes;
			if (em != null && success) {
				server.execute(em::invalidateRecipes);
			}
		});
	}

	/** Every block change in a loaded chunk of any level (LevelChunkMixin). */
	public static void onBlockChanged(ServerLevel level, BlockPos pos) {
		EpisodeManager em = episodes;
		if (em != null && level.getServer().isSameThread()) {
			em.onBlockChanged(level, pos);
		}
	}

	/** The episode manager for this server, or null if control is disabled or not started yet. */
	public static @Nullable EpisodeManager episodesFor(MinecraftServer server) {
		return lockstepFor(server) != null ? episodes : null;
	}

	/** The lockstep controller for this server, or null if control is disabled or not started yet. */
	public static @Nullable Lockstep lockstepFor(MinecraftServer server) {
		Lockstep ls = lockstep;
		return ls != null && ls.server() == server ? ls : null;
	}
}
