package neurogenesis.mc.sim;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.SplittableRandom;

import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.phys.Vec3;
import org.jspecify.annotations.Nullable;

import neurogenesis.mc.NeuroGenesisMod;
import neurogenesis.mc.agent.AgentManager;
import neurogenesis.mc.agent.AgentPlayer;
import neurogenesis.mc.crafting.RecipeIndex;
import neurogenesis.mc.obs.ObservationBuilder;
import neurogenesis.mc.proto.v1.AgentAction;
import neurogenesis.mc.proto.v1.AgentConfig;
import neurogenesis.mc.proto.v1.Asset;
import neurogenesis.mc.proto.v1.EpisodeInfo;
import neurogenesis.mc.proto.v1.ObsConfig;
import neurogenesis.mc.proto.v1.Reset;
import neurogenesis.mc.proto.v1.SmellConfig;
import neurogenesis.mc.proto.v1.Spec;
import neurogenesis.mc.proto.v1.Step;
import neurogenesis.mc.proto.v1.StepResult;
import neurogenesis.mc.scene.AssetPlacer;
import neurogenesis.mc.scene.FoodSpawner;
import neurogenesis.mc.scene.Region;
import neurogenesis.mc.scene.SceneManager;
import neurogenesis.mc.scene.SceneSpec;
import neurogenesis.mc.scene.SpawnFinder;
import neurogenesis.mc.sense.SmellField;
import neurogenesis.mc.sense.SmellSense;
import neurogenesis.mc.world.WorldSetup;

/** Owns the episode: scene, agents, food, senses and observations. All calls happen on the server thread. */
public final class EpisodeManager implements Simulation {
	public static final int MAX_AGENTS = 64;
	/** Highest smell field (cells per column); taller relief keeps the top of the band. */
	private static final int MAX_SMELL_LAYERS = 128;

	private final MinecraftServer server;
	private final WorldSetup worldSetup = new WorldSetup();
	private final SceneManager scenes;
	private final AgentManager agents;
	private final FoodSpawner food = new FoodSpawner();

	private @Nullable SceneSpec spec;
	private SceneManager.@Nullable Prepared scene;
	private @Nullable SmellSense smell;
	private @Nullable EpisodeInfo pendingInfo;
	private SplittableRandom rng = new SplittableRandom(0);
	private @Nullable RecipeIndex recipeIndex;
	private ObsConfig obsConfig = ObsConfig.getDefaultInstance();
	private boolean ready;
	private int episodeTick;
	private int maxEpisodeTicks;

	public EpisodeManager(MinecraftServer server) {
		this.server = server;
		this.scenes = new SceneManager(server);
		this.agents = new AgentManager(server);
	}

	public AgentManager agents() {
		return agents;
	}

	public boolean isReady() {
		return ready;
	}

	public int episodeTick() {
		return episodeTick;
	}

	/** The level and region of the current episode, or null before the first reset. */
	public SceneManager.@Nullable Prepared scene() {
		return scene;
	}

	public RecipeIndex recipes() {
		if (recipeIndex == null) {
			recipeIndex = RecipeIndex.build(server);
		}
		return recipeIndex;
	}

	/** Recipes can change with datapack reloads (/reload). */
	public void invalidateRecipes() {
		recipeIndex = null;
		for (AgentPlayer agent : agents.agents()) {
			agent.craftable().invalidate();
		}
	}

	/** Every block change in any level (server thread, see LevelChunkMixin). */
	public void onBlockChanged(ServerLevel level, BlockPos pos) {
		scenes.onBlockChanged(level, pos);
		SceneManager.Prepared s = scene;
		SmellSense sense = smell;
		if (sense != null && s != null && s.level() == level) {
			sense.field().setSolid(pos.getX(), pos.getY(), pos.getZ(), blocksSmell(level, pos));
		}
	}

	@Override
	public Spec spec() {
		String modVersion = FabricLoader.getInstance().getModContainer(NeuroGenesisMod.MOD_ID)
			.map(c -> c.getMetadata().getVersion().getFriendlyString()).orElse("unknown");
		return Spec.newBuilder()
			.setProtocolVersion(NeuroGenesisMod.PROTOCOL_VERSION)
			.setMinecraftVersion(SharedConstants.getCurrentVersion().name())
			.setModVersion(modVersion)
			.setServerTick(server.getTickCount())
			.setMaxAgents(MAX_AGENTS)
			.addAllItemVocab(Vocab.items())
			.addAllBlockVocab(Vocab.blocks())
			.addAllEntityVocab(Vocab.entities())
			.addAllMenuVocab(Vocab.menus())
			.addAllRecipeVocab(recipes().entries().stream().map(RecipeIndex.Entry::proto).toList())
			.build();
	}

	@Override
	public void reset(Reset reset) {
		// Validate everything first, so a bad request leaves the world as it was.
		if (reset.getAgentsCount() > MAX_AGENTS) {
			throw new IllegalArgumentException("at most " + MAX_AGENTS + " agents are supported");
		}
		List<AgentConfig> configs = reset.getAgentsList();
		AgentManager.validate(configs);
		SceneSpec newSpec = SceneSpec.from(reset.getScene(), server);

		worldSetup.ensure(server);
		ready = false;
		rng = new SplittableRandom(reset.getSeed());
		SceneManager.Prepared prepared = scenes.prepare(newSpec);
		ServerLevel level = prepared.level();
		Region region = prepared.region();
		level.getRandom().setSeed(reset.getSeed());

		List<Vec3> explicitSpawns = new ArrayList<>();
		for (AgentConfig config : configs) {
			if (config.hasSpawnPos()) {
				explicitSpawns.add(placement(level, region, config.getSpawnPos().getX(), config.getSpawnPos().getY(),
					config.getSpawnPos().getZ(), config.getOnSurface()));
			}
		}
		int[] assetCounts = placeAssets(level, newSpec, explicitSpawns, prepared.restorable());

		List<Vec3> spawns = new ArrayList<>();
		List<Float> yaws = new ArrayList<>();
		int explicit = 0;
		for (AgentConfig config : configs) {
			spawns.add(config.hasSpawnPos() ? explicitSpawns.get(explicit++) : randomSpawn(level, region, spawns, explicitSpawns));
			yaws.add(config.hasSpawnYaw() ? config.getSpawnYaw() : (float) (rng.nextDouble() * 360.0 - 180.0));
		}
		agents.reset(level, configs, spawns, yaws, newSpec.gameMode());
		food.reset(level, newSpec, rng, spawns);
		spec = newSpec;
		scene = prepared;
		smell = buildSmell(level, newSpec);

		obsConfig = reset.getObs();
		episodeTick = 0;
		maxEpisodeTicks = reset.getMaxEpisodeTicks();
		pendingInfo = EpisodeInfo.newBuilder()
			.setLevel(level.dimension().identifier().toString())
			.setDimension(prepared.dimension())
			.setRegionMinX(region.minX())
			.setRegionMinZ(region.minZ())
			.setRegionSizeX(region.sizeX())
			.setRegionSizeZ(region.sizeZ())
			.setMinY(level.getMinY())
			.setMaxY(level.getMaxY() + 1)
			.setTerrainSeed(prepared.terrainSeed())
			.setBaseRebuilt(prepared.rebuilt())
			.setAssetsPlaced(assetCounts[0])
			.setAssetsFailed(assetCounts[1])
			.build();
		ready = true;
	}

	@Override
	public boolean ready() {
		return ready;
	}

	@Override
	public void applyActions(Step step) {
		// Check every action before applying any, so a bad step leaves every agent's input as it was.
		for (AgentAction action : step.getActionsList()) {
			agents.get(action.getAgentId()); // unknown agent_id: IllegalArgumentException
			if (!Float.isFinite(action.getCameraDyaw()) || !Float.isFinite(action.getCameraDpitch())) {
				throw new IllegalArgumentException("agent " + action.getAgentId() + ": camera turn must be finite, got ("
					+ action.getCameraDyaw() + ", " + action.getCameraDpitch() + ")");
			}
		}
		Set<Integer> mentioned = new HashSet<>();
		int ticks = Math.max(1, step.getTicks());   // as many as Lockstep runs for this step
		for (AgentAction action : step.getActionsList()) {
			AgentPlayer agent = agents.get(action.getAgentId());
			mentioned.add(action.getAgentId());
			if (!agent.isTerminated()) {
				agent.input().set(action, ticks);
			}
		}
		for (AgentPlayer agent : agents.agents()) {
			if (!mentioned.contains(agent.agentId())) {
				agent.input().releaseAll();
			}
		}
	}

	@Override
	public void afterTick() {
		if (!ready || scene == null) {
			return;
		}
		episodeTick++;
		ServerLevel level = scene.level();
		for (AgentPlayer agent : agents.agents()) {
			if (agent.consumeDeath()) {
				if (agent.respawnOnDeath()) {
					List<Vec3> others = new ArrayList<>();   // keep 1.5 blocks from the agents still in the episode
					for (AgentPlayer other : agents.agents()) {
						if (other != agent && !other.isTerminated()) {
							others.add(other.position());
						}
					}
					agents.respawn(agent, randomSpawn(level, scene.region(), others, List.of()),
						(float) (rng.nextDouble() * 360.0 - 180.0));
				} else {
					agent.markTerminated();
					agent.gameMode.changeGameModeForPlayer(GameType.SPECTATOR);
				}
			}
		}
		food.tick(level);
		if (smell != null) {
			smell.field().step(food.sources());
		}
	}

	@Override
	public StepResult.Builder observe() {
		boolean truncated = maxEpisodeTicks > 0 && episodeTick >= maxEpisodeTicks;
		StepResult.Builder result = StepResult.newBuilder().setEpisodeTick(episodeTick);
		RecipeIndex index = obsConfig.getCraftable() ? recipes() : null;
		for (AgentPlayer agent : agents.agents()) {
			result.addObs(ObservationBuilder.build(agent, smell, index, truncated));
		}
		if (pendingInfo != null) {
			result.setEpisode(pendingInfo);
			pendingInfo = null;
		}
		return result;
	}

	@Override
	public void detach() {
		agents.removeAll();
		scenes.restoreCurrent(); // nothing of the last episode lingers (food, changed blocks)
		scenes.parkAll();        // and no scene level is simulated until the next reset
		ready = false;
		episodeTick = 0;
	}

	/** Scene-relative x/z and absolute y (or the ground height) to a world position. */
	private static Vec3 placement(ServerLevel level, Region region, double relX, double y, double relZ, boolean onSurface) {
		Vec3 p = region.toWorld(relX, y, relZ);
		if (onSurface) {
			p = new Vec3(p.x, SpawnFinder.surfaceY(level, (int) Math.floor(p.x), (int) Math.floor(p.z)), p.z);
		}
		return p;
	}

	/** A random standable spot at least 1.5 blocks from the other spawns; the region centre if there is none. */
	private Vec3 randomSpawn(ServerLevel level, Region region, List<Vec3> others, List<Vec3> more) {
		List<Vec3> avoid = new ArrayList<>(others);
		avoid.addAll(more);
		Vec3 p = SpawnFinder.randomSpot(level, region, rng, avoid, 1.5, 500);
		if (p == null) {
			p = SpawnFinder.randomSpot(level, region, rng, List.of(), 0, 2000);
		}
		if (p == null) {
			int cx = (int) Math.floor(region.centerX()), cz = (int) Math.floor(region.centerZ());
			p = new Vec3(cx + 0.5, SpawnFinder.surfaceY(level, cx, cz), cz + 0.5);
		}
		return p;
	}

	/** Places the scene's assets; returns {placed, failed}. */
	private int[] placeAssets(ServerLevel level, SceneSpec s, List<Vec3> spawns, BoundingBox limit) {
		int placed = 0, failed = 0;
		List<Vec3> taken = new ArrayList<>(spawns);
		for (Asset asset : s.assets()) {
			var where = asset.getPlacement();
			if (where.hasAt()) {
				Vec3 p = placement(level, s.region(), where.getAt().getX(), where.getAt().getY(), where.getAt().getZ(), where.getOnSurface());
				if (AssetPlacer.place(level, asset, BlockPos.containing(p), rng.nextLong(), limit)) {
					placed++;
				} else {
					failed++;
				}
				continue;
			}
			int count = where.getCount() > 0 ? (int) where.getCount() : 1;
			for (int i = 0; i < count; i++) {
				Vec3 p = SpawnFinder.randomSpot(level, s.region(), rng, taken, where.getMinDist(), 500);
				if (p != null && AssetPlacer.place(level, asset, BlockPos.containing(p), rng.nextLong(), limit)) {
					taken.add(p);
					placed++;
				} else {
					failed++;
				}
			}
		}
		return new int[]{placed, failed};
	}

	private @Nullable SmellSense buildSmell(ServerLevel level, SceneSpec s) {
		SmellConfig c = s.smell();
		if (!c.getEnabled()) {
			return null;
		}
		Region r = s.region();
		int lowest = Integer.MAX_VALUE, highest = Integer.MIN_VALUE;
		for (int x = r.minX(); x < r.maxX(); x++) {
			for (int z = r.minZ(); z < r.maxZ(); z++) {
				int y = SpawnFinder.surfaceY(level, x, z);
				lowest = Math.min(lowest, y);
				highest = Math.max(highest, y);
			}
		}
		int band = c.getBandHeight() > 0 ? (int) c.getBandHeight() : 4;
		int originY = lowest;
		int layers = highest - lowest + band;
		if (layers > MAX_SMELL_LAYERS) {
			originY = highest + band - MAX_SMELL_LAYERS;
			layers = MAX_SMELL_LAYERS;
		}
		double diffusion = c.getDiffusion() > 0 ? c.getDiffusion() : 0.2;
		double decay = c.getDecayLength() > 0
			? diffusion / ((double) c.getDecayLength() * c.getDecayLength())
			: c.getDecay() > 0 ? c.getDecay() : 0.01;
		SmellField field = new SmellField(r.minX(), originY, r.minZ(), r.sizeX(), layers, r.sizeZ(),
			diffusion, Math.min(decay, 0.99), c.getEmission() > 0 ? c.getEmission() : 1.0);
		BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
		for (int x = r.minX(); x < r.maxX(); x++) {
			for (int z = r.minZ(); z < r.maxZ(); z++) {
				for (int y = originY; y < originY + layers; y++) {
					field.setSolid(x, y, z, blocksSmell(level, pos.set(x, y, z)));
				}
			}
		}
		int prewarm = c.getPrewarmTicks() > 0 ? (int) c.getPrewarmTicks() : 400;
		List<Vec3> sources = food.sources();
		for (int i = 0; i < prewarm; i++) {
			field.step(sources);
		}
		return new SmellSense(field,
			c.getAntennaLateral() > 0 ? c.getAntennaLateral() : 0.3,
			c.getAntennaForward() > 0 ? c.getAntennaForward() : 0.3);
	}

	/** Smell passes through anything that is not a full solid block (air, plants, slabs' open half, fences, ...). */
	private static boolean blocksSmell(ServerLevel level, BlockPos pos) {
		return level.getBlockState(pos).isCollisionShapeFullBlock(level, pos);
	}
}
