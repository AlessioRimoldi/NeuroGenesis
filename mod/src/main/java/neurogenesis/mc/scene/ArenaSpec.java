package neurogenesis.mc.scene;

import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.world.level.block.Block;

import neurogenesis.mc.proto.v1.ArenaScene;

/**
 * An {@link ArenaScene} with defaults applied and blocks resolved. The inner floor area starts at {@link #ORIGIN};
 * the floor blocks are one below it.
 */
public record ArenaSpec(int sizeX, int sizeZ, int wallHeight, Block floor, Block wall) {
	public static final BlockPos ORIGIN = new BlockPos(0, 64, 0);
	/** Height above the floor that is part of the arena (cleared to air, apart from the walls). */
	public static final int CLEAR_HEIGHT = 24;

	public static ArenaSpec from(ArenaScene c) {
		int sx = c.getSizeX() > 0 ? c.getSizeX() : 32;
		int sz = c.getSizeZ() > 0 ? c.getSizeZ() : 32;
		if (sx > Region.MAX_SIZE || sz > Region.MAX_SIZE) {
			throw new IllegalArgumentException("arena sides must be <= " + Region.MAX_SIZE);
		}
		int wall = c.getWallHeight() > 0 ? Math.min(c.getWallHeight(), CLEAR_HEIGHT) : 3;
		Block floor = block(c.getFloorBlock().isEmpty() ? "minecraft:grass_block" : c.getFloorBlock());
		Block wallBlock = block(c.getWallBlock().isEmpty() ? "minecraft:stone_bricks" : c.getWallBlock());
		return new ArenaSpec(sx, sz, wall, floor, wallBlock);
	}

	public Region region() {
		return new Region(ORIGIN.getX(), ORIGIN.getZ(), sizeX, sizeZ);
	}

	static Block block(String id) {
		Identifier key = Identifier.tryParse(id);
		if (key == null) {
			throw new IllegalArgumentException("invalid block id " + id);
		}
		return BuiltInRegistries.BLOCK.getOptional(key)
			.orElseThrow(() -> new IllegalArgumentException("unknown block " + id));
	}
}
