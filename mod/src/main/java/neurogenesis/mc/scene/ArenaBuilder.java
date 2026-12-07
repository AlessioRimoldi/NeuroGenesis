package neurogenesis.mc.scene;

import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;

/**
 * Builds a walled arena on a floor slab in an empty level, clearing what a previous arena of another shape left
 * behind. Only blocks that differ from the target are written. The caller keeps the chunks loaded.
 */
public final class ArenaBuilder {
	private int prevMinX, prevMinZ, prevMaxX, prevMaxZ; // previous footprint incl. walls (inclusive)
	private boolean hasPrev;

	/** The block area (walls included) the arena with this spec occupies, as chunk coordinates (inclusive). */
	public static int[] chunkBounds(ArenaSpec spec) {
		int ox = ArenaSpec.ORIGIN.getX();
		int oz = ArenaSpec.ORIGIN.getZ();
		return new int[]{(ox - 1) >> 4, (oz - 1) >> 4, (ox + spec.sizeX()) >> 4, (oz + spec.sizeZ()) >> 4};
	}

	public void build(ServerLevel level, ArenaSpec spec) {
		int ox = ArenaSpec.ORIGIN.getX();
		int oz = ArenaSpec.ORIGIN.getZ();
		int oy = ArenaSpec.ORIGIN.getY();
		int minX = ox - 1, minZ = oz - 1, maxX = ox + spec.sizeX(), maxZ = oz + spec.sizeZ();
		int areaMinX = hasPrev ? Math.min(minX, prevMinX) : minX;
		int areaMinZ = hasPrev ? Math.min(minZ, prevMinZ) : minZ;
		int areaMaxX = hasPrev ? Math.max(maxX, prevMaxX) : maxX;
		int areaMaxZ = hasPrev ? Math.max(maxZ, prevMaxZ) : maxZ;

		// Remove leftovers first so that falling/dropped items do not survive the rebuild.
		AABB area = new AABB(areaMinX - 2, oy - 4, areaMinZ - 2, areaMaxX + 3, oy + ArenaSpec.CLEAR_HEIGHT + 8, areaMaxZ + 3);
		for (Entity entity : level.getEntities((Entity) null, area, e -> !(e instanceof Player))) {
			entity.discard();
		}

		BlockState floor = spec.floor().defaultBlockState();
		BlockState wall = spec.wall().defaultBlockState();
		BlockState air = Blocks.AIR.defaultBlockState();
		BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
		int flags = Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE;
		for (int x = areaMinX; x <= areaMaxX; x++) {
			for (int z = areaMinZ; z <= areaMaxZ; z++) {
				boolean inFootprint = x >= minX && x <= maxX && z >= minZ && z <= maxZ;
				boolean onWall = inFootprint && (x == minX || x == maxX || z == minZ || z == maxZ);
				for (int y = oy - 1; y < oy + ArenaSpec.CLEAR_HEIGHT; y++) {
					BlockState target;
					if (y == oy - 1) {
						target = inFootprint ? floor : air;
					} else if (onWall && y < oy + spec.wallHeight()) {
						target = wall;
					} else {
						target = air;
					}
					pos.set(x, y, z);
					if (level.getBlockState(pos) != target) {
						level.setBlock(pos, target, flags);
					}
				}
			}
		}
		prevMinX = minX;
		prevMinZ = minZ;
		prevMaxX = maxX;
		prevMaxZ = maxZ;
		hasPrev = true;
	}
}
