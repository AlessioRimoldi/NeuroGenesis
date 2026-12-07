package neurogenesis.mc.scene;

import net.minecraft.core.SectionPos;
import net.minecraft.world.phys.Vec3;

/**
 * The play area of a scene: [minX, minX + sizeX) x [minZ, minZ + sizeZ) in world blocks. Positions in scene configs
 * are relative to (minX, minZ) in x and z; y is absolute.
 */
public record Region(int minX, int minZ, int sizeX, int sizeZ) {
	public static final int MAX_SIZE = 256;

	public Region {
		if (sizeX < 1 || sizeZ < 1 || sizeX > MAX_SIZE || sizeZ > MAX_SIZE) {
			throw new IllegalArgumentException("region sides must be 1-" + MAX_SIZE + " blocks");
		}
	}

	public static Region centered(int centerX, int centerZ, int sizeX, int sizeZ) {
		return new Region(centerX - sizeX / 2, centerZ - sizeZ / 2, sizeX, sizeZ);
	}

	/** Exclusive. */
	public int maxX() {
		return minX + sizeX;
	}

	/** Exclusive. */
	public int maxZ() {
		return minZ + sizeZ;
	}

	public double centerX() {
		return minX + sizeX / 2.0;
	}

	public double centerZ() {
		return minZ + sizeZ / 2.0;
	}

	public boolean contains(double x, double z) {
		return x >= minX && x < maxX() && z >= minZ && z < maxZ();
	}

	/** Scene-relative x/z to world coordinates (y unchanged). */
	public Vec3 toWorld(double relX, double y, double relZ) {
		return new Vec3(minX + relX, y, minZ + relZ);
	}

	/** Side of the smallest square around the region, centred on it (the world border). */
	public int borderSize() {
		return Math.max(sizeX, sizeZ);
	}

	public int minChunkX() {
		return SectionPos.blockToSectionCoord(minX);
	}

	public int minChunkZ() {
		return SectionPos.blockToSectionCoord(minZ);
	}

	public int maxChunkX() {
		return SectionPos.blockToSectionCoord(maxX() - 1);
	}

	public int maxChunkZ() {
		return SectionPos.blockToSectionCoord(maxZ() - 1);
	}
}
