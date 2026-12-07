package neurogenesis.mc.scene;

import java.util.List;
import java.util.SplittableRandom;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.Vec3;
import org.jspecify.annotations.Nullable;

/**
 * Finds places to stand: a sturdy, safe block below, and two free (no collision, no fluid) blocks for feet and head.
 * Works in any dimension: under a ceiling (the Nether) the search starts below it instead of at the top surface.
 * The chunks must be loaded.
 */
public final class SpawnFinder {
	private SpawnFinder() {
	}

	/** Feet y of the highest standable spot in the column, or null (water, lava, void, no room). */
	public static @Nullable Integer standableY(ServerLevel level, int x, int z) {
		DimensionType type = level.dimensionType();
		BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
		if (!type.hasCeiling()) {
			int y = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x, z);
			return y > level.getMinY() && standable(level, pos.set(x, y, z)) ? y : null;
		}
		int top = Math.min(level.getMaxY(), level.getMinY() + type.logicalHeight() - 1) - 1;
		for (int y = top; y > level.getMinY(); y--) {
			if (standable(level, pos.set(x, y, z))) {
				return y;
			}
		}
		return null;
	}

	/** Top of the ground (first non-solid y) for smell bands and on_surface placement, even where nobody can stand. */
	public static int surfaceY(ServerLevel level, int x, int z) {
		Integer y = standableY(level, x, z);
		if (y != null) {
			return y;
		}
		return level.dimensionType().hasCeiling()
			? level.getMinY() + level.dimensionType().logicalHeight() / 2
			: level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x, z);
	}

	public static boolean standable(ServerLevel level, BlockPos feet) {
		BlockPos below = feet.below();
		BlockState ground = level.getBlockState(below);
		if (!ground.isFaceSturdy(level, below, Direction.UP) || !ground.getFluidState().isEmpty() || dangerous(ground)) {
			return false;
		}
		return free(level, feet) && free(level, feet.above());
	}

	private static boolean free(ServerLevel level, BlockPos pos) {
		BlockState state = level.getBlockState(pos);
		return state.getCollisionShape(level, pos).isEmpty() && state.getFluidState().isEmpty() && !dangerous(state);
	}

	private static boolean dangerous(BlockState state) {
		return state.is(Blocks.MAGMA_BLOCK) || state.is(Blocks.CACTUS) || state.is(Blocks.CAMPFIRE)
			|| state.is(Blocks.SOUL_CAMPFIRE) || state.is(Blocks.FIRE) || state.is(Blocks.SOUL_FIRE)
			|| state.is(Blocks.SWEET_BERRY_BUSH) || state.is(Blocks.POWDER_SNOW) || state.is(Blocks.WITHER_ROSE)
			|| state.is(Blocks.POINTED_DRIPSTONE) || state.is(Blocks.LAVA);
	}

	/**
	 * A random standable block-centre spot in the region, at least {@code minDist} from every point of {@code avoid},
	 * or null after {@code attempts} tries.
	 */
	public static @Nullable Vec3 randomSpot(ServerLevel level, Region region, SplittableRandom rng, List<Vec3> avoid,
											double minDist, int attempts) {
		for (int attempt = 0; attempt < attempts; attempt++) {
			int x = region.minX() + rng.nextInt(region.sizeX());
			int z = region.minZ() + rng.nextInt(region.sizeZ());
			Integer y = standableY(level, x, z);
			if (y == null) {
				continue;
			}
			Vec3 p = new Vec3(x + 0.5, y, z + 0.5);
			if (minDist > 0 && avoid.stream().anyMatch(a -> a.distanceTo(p) < minDist)) {
				continue;
			}
			return p;
		}
		return null;
	}
}
