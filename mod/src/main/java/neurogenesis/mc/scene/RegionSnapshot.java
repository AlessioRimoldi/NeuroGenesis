package neurogenesis.mc.scene;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import com.mojang.logging.LogUtils;
import it.unimi.dsi.fastutil.longs.LongOpenHashSet;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.ProblemReporter;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.entity.EntitySpawnRequest;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainer;
import net.minecraft.world.level.storage.TagValueInput;
import net.minecraft.world.level.storage.TagValueOutput;
import net.minecraft.world.phys.AABB;
import org.slf4j.Logger;

/**
 * A copy of every block, block entity and (non-player) entity in a range of chunks, over the full height of the level.
 * Block changes are reported with {@link #markDirty}; {@link #restore} rewrites only the chunk sections that changed,
 * so a reset after a short episode costs little. Block entities and entities are always restored in full (they can
 * change without a block change, e.g. a chest's contents).
 */
public final class RegionSnapshot {
	private static final Logger LOGGER = LogUtils.getLogger();
	/** No neighbour updates, drops, side effects or onPlace: put the exact old state back. */
	private static final int RESTORE_FLAGS = Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE | Block.UPDATE_SUPPRESS_DROPS
		| Block.UPDATE_SKIP_BLOCK_ENTITY_SIDEEFFECTS | Block.UPDATE_SKIP_ON_PLACE;

	private final ServerLevel level;
	private final int minChunkX, minChunkZ, maxChunkX, maxChunkZ;
	private final Map<Long, PalettedContainer<BlockState>> sections = new HashMap<>();
	private final Map<BlockPos, CompoundTag> blockEntities = new HashMap<>();
	private final List<CompoundTag> entities = new ArrayList<>();
	private final LongOpenHashSet dirty = new LongOpenHashSet();

	private RegionSnapshot(ServerLevel level, int minChunkX, int minChunkZ, int maxChunkX, int maxChunkZ) {
		this.level = level;
		this.minChunkX = minChunkX;
		this.minChunkZ = minChunkZ;
		this.maxChunkX = maxChunkX;
		this.maxChunkZ = maxChunkZ;
	}

	/** Captures the chunks [minChunkX, maxChunkX] x [minChunkZ, maxChunkZ] (inclusive), loading them if needed. */
	public static RegionSnapshot capture(ServerLevel level, int minChunkX, int minChunkZ, int maxChunkX, int maxChunkZ) {
		RegionSnapshot s = new RegionSnapshot(level, minChunkX, minChunkZ, maxChunkX, maxChunkZ);
		try (ProblemReporter.ScopedCollector reporter = new ProblemReporter.ScopedCollector(LOGGER)) {
			for (int cx = minChunkX; cx <= maxChunkX; cx++) {
				for (int cz = minChunkZ; cz <= maxChunkZ; cz++) {
					LevelChunk chunk = level.getChunk(cx, cz);
					LevelChunkSection[] chunkSections = chunk.getSections();
					for (int i = 0; i < chunkSections.length; i++) {
						int sy = level.getSectionYFromSectionIndex(i);
						s.sections.put(SectionPos.asLong(cx, sy, cz), chunkSections[i].getStates().copy());
					}
					for (BlockEntity be : chunk.getBlockEntities().values()) {
						TagValueOutput out = TagValueOutput.createWithContext(reporter, level.registryAccess());
						be.saveWithId(out);
						s.blockEntities.put(be.getBlockPos().immutable(), out.buildResult());
					}
				}
			}
			for (Entity e : level.getEntities((Entity) null, s.box(), e -> !(e instanceof Player) && !e.isPassenger())) {
				TagValueOutput out = TagValueOutput.createWithContext(reporter.forChild(e.problemPath()), level.registryAccess());
				if (e.save(out)) {
					s.entities.add(out.buildResult());
				}
			}
		}
		return s;
	}

	public ServerLevel level() {
		return level;
	}

	/** The blocks this snapshot restores: its chunks over the full height of the level. */
	public BoundingBox bounds() {
		return new BoundingBox(minChunkX << 4, level.getMinY(), minChunkZ << 4,
			((maxChunkX + 1) << 4) - 1, level.getMaxY(), ((maxChunkZ + 1) << 4) - 1);
	}

	public boolean covers(int chunkX, int chunkZ) {
		return chunkX >= minChunkX && chunkX <= maxChunkX && chunkZ >= minChunkZ && chunkZ <= maxChunkZ;
	}

	/** Called for every block change in the level (server thread). */
	public void markDirty(BlockPos pos) {
		int cx = SectionPos.blockToSectionCoord(pos.getX());
		int cz = SectionPos.blockToSectionCoord(pos.getZ());
		if (covers(cx, cz)) {
			dirty.add(SectionPos.asLong(cx, SectionPos.blockToSectionCoord(pos.getY()), cz));
		}
	}

	public int dirtySections() {
		return dirty.size();
	}

	/** Puts every block, block entity and entity back as captured. Returns the number of blocks rewritten. */
	public int restore() {
		long[] keys = dirty.toLongArray();
		dirty.clear();
		int changed = 0;
		BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
		for (long key : keys) {
			PalettedContainer<BlockState> saved = sections.get(key);
			if (saved == null) {
				continue;
			}
			int cx = SectionPos.x(key), sy = SectionPos.y(key), cz = SectionPos.z(key);
			LevelChunk chunk = level.getChunk(cx, cz);
			LevelChunkSection section = chunk.getSection(level.getSectionIndexFromSectionY(sy));
			for (int y = 0; y < 16; y++) {
				for (int z = 0; z < 16; z++) {
					for (int x = 0; x < 16; x++) {
						BlockState target = saved.get(x, y, z);
						if (section.getBlockState(x, y, z) != target) {
							pos.set((cx << 4) + x, (sy << 4) + y, (cz << 4) + z);
							level.setBlock(pos, target, RESTORE_FLAGS);
							changed++;
						}
					}
				}
			}
		}
		dirty.clear(); // the restore itself reported its changes

		try (ProblemReporter.ScopedCollector reporter = new ProblemReporter.ScopedCollector(LOGGER)) {
			for (var entry : blockEntities.entrySet()) {
				BlockEntity be = level.getBlockEntity(entry.getKey());
				if (be != null) {
					be.loadWithComponents(TagValueInput.create(reporter.forChild(be.problemPath()), level.registryAccess(), entry.getValue()));
					be.setChanged();
					BlockState state = level.getBlockState(entry.getKey());
					level.sendBlockUpdated(entry.getKey(), state, state, Block.UPDATE_CLIENTS);
				}
			}
			for (Entity e : level.getEntities((Entity) null, box(), e -> !(e instanceof Player))) {
				e.discard();
			}
			for (CompoundTag saved : entities) {
				CompoundTag tag = saved.copy();
				tag.remove("UUID"); // the discarded original may still be known by its UUID
				EntityType.create(TagValueInput.create(reporter, level.registryAccess(), tag), level,
						new EntitySpawnRequest(EntitySpawnReason.LOAD, true))
					.ifPresent(level::addFreshEntityWithPassengers);
			}
		}
		return changed;
	}

	private AABB box() {
		return new AABB(minChunkX << 4, level.getMinY(), minChunkZ << 4,
			(maxChunkX + 1) << 4, level.getMaxY() + 1, (maxChunkZ + 1) << 4);
	}
}
