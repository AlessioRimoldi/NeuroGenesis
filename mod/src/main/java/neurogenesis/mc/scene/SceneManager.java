package neurogenesis.mc.scene;

import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

import it.unimi.dsi.fastutil.longs.LongOpenHashSet;
import it.unimi.dsi.fastutil.longs.LongSet;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.SectionPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.WorldDimensions;
import org.jspecify.annotations.Nullable;
import xyz.nucleoid.fantasy.Fantasy;
import xyz.nucleoid.fantasy.RuntimeLevelConfig;
import xyz.nucleoid.fantasy.RuntimeLevelHandle;
import xyz.nucleoid.fantasy.util.VoidChunkGenerator;

import neurogenesis.mc.NeuroGenesisMod;
import neurogenesis.mc.mixin.ServerLevelAccessor;
import neurogenesis.mc.proto.v1.Dimension;

/**
 * Owns the levels scenes run in (Fantasy runtime levels, deleted when the server stops): one void level for arenas,
 * and the most recent generated level. A scene's base is built or generated once, snapshotted, and restored from the
 * snapshot on later resets with the same base. Only the current scene's level is simulated: the other one is
 * <em>parked</em> (kept loaded for a fast switch back, but not ticked; see ServerLevelMixin), and so are both while no
 * Python client is attached. All methods run on the server thread.
 */
public final class SceneManager {
	public static final String NAMESPACE = NeuroGenesisMod.MOD_ID;
	/** Chunks around the play area that are kept loaded and restored too (things spill over the border). */
	private static final int MARGIN_CHUNKS = 1;
	/** Longest wait for new chunks to become entity-ticking before the base is snapshotted anyway (with a warning). */
	private static final long ENTITY_WAIT_NANOS = 30_000_000_000L;
	private static final ResourceKey<DimensionType> END_WITHOUT_DRAGON =
		ResourceKey.create(Registries.DIMENSION_TYPE, Identifier.fromNamespaceAndPath(NAMESPACE, "the_end"));
	/** Per-level structure generation (read on chunk worker threads, see StructureGenerationMixin). */
	private static final Map<ResourceKey<Level>, Boolean> STRUCTURES = new ConcurrentHashMap<>();
	/** Scene levels that are kept but not simulated (read by ServerLevelMixin). */
	private static final Set<ResourceKey<Level>> PARKED = ConcurrentHashMap.newKeySet();

	private final MinecraftServer server;
	private final ArenaBuilder arenaBuilder = new ArenaBuilder();
	private @Nullable Slot arena;
	private @Nullable Slot generated;
	private @Nullable Slot current;
	private int levelCounter;

	/** A runtime level with its base: what was built in it, the snapshot of that, the chunks kept loaded. */
	private static final class Slot {
		final RuntimeLevelHandle handle;
		final RuntimeLevelConfig config;
		final ServerLevel level;
		final Dimension dimension;
		final long terrainSeed;
		final SceneSpec.@Nullable GeneratedSpec key;
		@Nullable Object baseKey;
		@Nullable RegionSnapshot snapshot;
		final LongSet forced = new LongOpenHashSet();

		Slot(RuntimeLevelHandle handle, RuntimeLevelConfig config, Dimension dimension, long terrainSeed,
			 SceneSpec.@Nullable GeneratedSpec key) {
			this.handle = handle;
			this.config = config;
			this.level = handle.asLevel();
			this.dimension = dimension;
			this.terrainSeed = terrainSeed;
			this.key = key;
		}
	}

	/**
	 * The scene an episode runs in after {@link #prepare}. {@code restorable}: the blocks the next reset restores;
	 * assets are kept inside it, so nothing they place outlives the episode.
	 */
	public record Prepared(ServerLevel level, Region region, Dimension dimension, long terrainSeed, boolean rebuilt,
						   BoundingBox restorable) {
	}

	public SceneManager(MinecraftServer server) {
		this.server = server;
	}

	/** Called by the chunk generator for every new chunk's structure starts (any thread). */
	public static boolean structuresEnabled(ServerLevel level, boolean serverDefault) {
		Boolean enabled = STRUCTURES.get(level.dimension());
		return enabled != null ? enabled : serverDefault;
	}

	/** True for a scene level that is kept but must not be simulated (any thread). */
	public static boolean isParked(ServerLevel level) {
		return PARKED.contains(level.dimension());
	}

	/** Stops simulating every scene level (e.g. when the Python client leaves); the next prepare resumes its own. */
	public void parkAll() {
		for (Slot slot : new Slot[]{arena, generated}) {
			if (slot != null) {
				PARKED.add(slot.level.dimension());
			}
		}
	}

	public @Nullable ServerLevel level() {
		return current != null ? current.level : null;
	}

	/**
	 * Makes the scene's level ready: restores its base from the snapshot, or builds/generates it (slow) when the base
	 * changed. Applies the world rules and the world border. Does not place assets, food or agents.
	 */
	public Prepared prepare(SceneSpec spec) {
		Slot slot = spec.isArena() ? arenaSlot() : generatedSlot(Objects.requireNonNull(spec.generated()));
		PARKED.remove(slot.level.dimension());
		for (Slot other : new Slot[]{arena, generated}) {
			if (other != null && other != slot) {
				PARKED.add(other.level.dimension()); // kept for a fast switch back, not simulated meanwhile
			}
		}
		Object baseKey = spec.isArena() ? spec.arena() : spec.region();
		boolean rebuilt;
		if (slot.snapshot != null && slot.baseKey != null && slot.baseKey.equals(baseKey)) {
			slot.snapshot.restore();
			rebuilt = false;
		} else {
			long t0 = System.nanoTime();
			if (slot.snapshot != null) {
				slot.snapshot.restore(); // leave the old base clean before building the new one around it
			}
			int[] chunks = spec.isArena() ? arenaChunks(Objects.requireNonNull(spec.arena())) : regionChunks(spec.region());
			keepLoaded(slot, chunks);
			if (spec.isArena()) {
				arenaBuilder.build(slot.level, spec.arena());
			}
			slot.snapshot = RegionSnapshot.capture(slot.level, chunks[0], chunks[1], chunks[2], chunks[3]);
			slot.baseKey = baseKey;
			rebuilt = true;
			NeuroGenesisMod.LOGGER.info("Scene base ready in {} ({} chunks) in {} ms", slot.level.dimension().identifier(),
				(chunks[2] - chunks[0] + 1) * (chunks[3] - chunks[1] + 1), (System.nanoTime() - t0) / 1_000_000L);
		}
		SceneRules.apply(slot.level, slot.config, spec.rules());
		if (!spec.isArena()) { // arenas have walls; their level keeps the default (huge) border
			var border = slot.level.getWorldBorder();
			border.setCenter(spec.region().centerX(), spec.region().centerZ());
			border.setSize(spec.region().borderSize());
		}
		current = slot;
		return new Prepared(slot.level, spec.region(), slot.dimension, slot.terrainSeed, rebuilt,
			Objects.requireNonNull(slot.snapshot).bounds());
	}

	/** Every block change in any level (server thread): marks snapshot sections dirty. */
	public void onBlockChanged(ServerLevel level, BlockPos pos) {
		for (Slot slot : new Slot[]{arena, generated}) {
			if (slot != null && slot.level == level && slot.snapshot != null) {
				slot.snapshot.markDirty(pos);
			}
		}
	}

	/** Restores the current scene's base (e.g. when the Python client leaves), so nothing lingers in the level. */
	public void restoreCurrent() {
		if (current != null && current.snapshot != null) {
			current.snapshot.restore();
		}
	}

	private Slot arenaSlot() {
		if (arena == null) {
			RuntimeLevelConfig config = new RuntimeLevelConfig()
				.setDimensionType(Fantasy.DEFAULT_DIM_TYPE)
				.setGenerator(new VoidChunkGenerator(server))
				.setShouldTickTime(true);
			arena = open("arena", config, Dimension.DIMENSION_OVERWORLD, 0L, null, false);
		}
		return arena;
	}

	private Slot generatedSlot(SceneSpec.GeneratedSpec key) {
		if (generated != null && key.equals(generated.key)) {
			return generated;
		}
		if (generated != null) {
			if (current == generated) {
				current = null;
			}
			STRUCTURES.remove(generated.level.dimension());
			PARKED.remove(generated.level.dimension());
			generated.handle.delete();
			generated = null;
		}
		WorldDimensions dimensions = server.registryAccess().lookupOrThrow(Registries.WORLD_PRESET)
			.getOrThrow(key.preset()).value().createWorldDimensions();
		ResourceKey<LevelStem> stemKey = switch (key.dimension()) {
			case DIMENSION_NETHER -> LevelStem.NETHER;
			case DIMENSION_END -> LevelStem.END;
			default -> LevelStem.OVERWORLD;
		};
		LevelStem stem = dimensions.get(stemKey).orElseThrow(() ->
			new IllegalArgumentException("world preset " + key.preset().identifier() + " has no " + SceneSpec.dimensionName(key.dimension())));
		Holder<DimensionType> type = key.dimension() == Dimension.DIMENSION_END
			? server.registryAccess().lookupOrThrow(Registries.DIMENSION_TYPE).getOrThrow(END_WITHOUT_DRAGON)
			: stem.type();
		RuntimeLevelConfig config = new RuntimeLevelConfig()
			.setSeed(key.seed())
			.setDimensionType(type)
			.setGenerator(stem.generator())
			.setShouldTickTime(true);
		generated = open("scene_" + (++levelCounter), config, key.dimension(), key.seed(), key, key.structures());
		return generated;
	}

	private Slot open(String path, RuntimeLevelConfig config, Dimension dimension, long seed,
					  SceneSpec.@Nullable GeneratedSpec key, boolean structures) {
		Identifier id = Identifier.fromNamespaceAndPath(NAMESPACE, path);
		STRUCTURES.put(ResourceKey.create(Registries.DIMENSION, id), structures);
		RuntimeLevelHandle handle = Fantasy.get(server).openTemporaryLevel(id, config);
		handle.setTickWhenEmpty(true);
		NeuroGenesisMod.LOGGER.info("Opened scene level {} ({}, seed {})", id, SceneSpec.dimensionName(dimension), seed);
		return new Slot(handle, config, dimension, seed, key);
	}

	/**
	 * Loads (generating if needed) and keeps loaded exactly these chunks of the slot's level, and returns once all of
	 * them are entity-ticking with their entities loaded.
	 */
	private static void keepLoaded(Slot slot, int[] c) {
		var chunks = slot.level.getChunkSource();
		LongSet wanted = new LongOpenHashSet();
		for (int cx = c[0]; cx <= c[2]; cx++) {
			for (int cz = c[1]; cz <= c[3]; cz++) {
				wanted.add(ChunkPos.pack(cx, cz));
			}
		}
		for (long pos : slot.forced.toLongArray()) {
			if (!wanted.contains(pos)) {
				chunks.updateChunkForced(ChunkPos.unpack(pos), false);
				slot.forced.remove(pos);
			}
		}
		// Ticket everything first so the chunks generate in parallel, then wait for each.
		for (long pos : wanted) {
			if (slot.forced.add(pos)) {
				chunks.updateChunkForced(ChunkPos.unpack(pos), true);
			}
		}
		for (long pos : wanted) {
			ChunkPos cp = ChunkPos.unpack(pos);
			slot.level.getChunk(cp.x(), cp.z());
		}
		awaitEntities(slot.level, wanted);
	}

	/**
	 * getChunk returns once a chunk is generated, but the chunk reaches the entity system (entity-ticking status, its
	 * stored entities loaded) only later, through tasks that lockstep's back-to-back ticks would outrun: until then
	 * its entities are hidden (not picked up, not found by lookups) and a snapshot would miss them. Waits for that like
	 * vanilla's ServerLevel.waitForEntities, running the server's tasks meanwhile; no level ticks during the wait, so
	 * the finished entity loads are taken in here (the level's tick would do it otherwise).
	 */
	private static void awaitEntities(ServerLevel level, LongSet chunks) {
		long deadline = System.nanoTime() + ENTITY_WAIT_NANOS;
		var entities = ((ServerLevelAccessor) level).ng$entityManager();
		level.getServer().managedBlock(() -> {
			entities.processPendingLoads();
			for (long pos : chunks) {
				if (!level.areEntitiesActuallyLoadedAndTicking(ChunkPos.unpack(pos))) {
					return System.nanoTime() > deadline;
				}
			}
			return true;
		});
		for (long pos : chunks) {
			if (!level.areEntitiesActuallyLoadedAndTicking(ChunkPos.unpack(pos))) {
				NeuroGenesisMod.LOGGER.warn("Scene chunks of {} not entity-ticking after {} s; going on anyway",
					level.dimension().identifier(), ENTITY_WAIT_NANOS / 1_000_000_000L);
				return;
			}
		}
	}

	private static int[] arenaChunks(ArenaSpec spec) {
		int[] c = ArenaBuilder.chunkBounds(spec);
		return new int[]{c[0] - MARGIN_CHUNKS, c[1] - MARGIN_CHUNKS, c[2] + MARGIN_CHUNKS, c[3] + MARGIN_CHUNKS};
	}

	/** Chunks under the world-border square around the region, plus the margin. */
	private static int[] regionChunks(Region r) {
		double half = r.borderSize() / 2.0;
		int minX = (int) Math.floor(r.centerX() - half), maxX = (int) Math.ceil(r.centerX() + half) - 1;
		int minZ = (int) Math.floor(r.centerZ() - half), maxZ = (int) Math.ceil(r.centerZ() + half) - 1;
		return new int[]{
			SectionPos.blockToSectionCoord(minX) - MARGIN_CHUNKS, SectionPos.blockToSectionCoord(minZ) - MARGIN_CHUNKS,
			SectionPos.blockToSectionCoord(maxX) + MARGIN_CHUNKS, SectionPos.blockToSectionCoord(maxZ) + MARGIN_CHUNKS};
	}
}
