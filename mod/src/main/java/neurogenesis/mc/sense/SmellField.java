package neurogenesis.mc.sense;

import java.util.List;

import net.minecraft.world.phys.Vec3;

/**
 * A 3-D diffusing scalar field ("smell") over a box of block cells. Each game tick: sources emit, the field diffuses
 * (explicit finite differences, sub-stepped for stability) and decays. Solid cells and the box faces are no-flux
 * walls, so smell only travels through air: a wall blocks it unless there is a way around (over or through a gap),
 * and the decay limits how far that way can be ({@code sqrt(diffusion / decay)} blocks per e-fold).
 *
 * <p>Pure Java with no Minecraft state, so it can be unit-tested. Coordinates are world blocks; cell (i, j, k) is the
 * block (originX + i, originY + j, originZ + k).
 */
public final class SmellField {
	/** Explicit 3-D diffusion is stable for alpha <= 1/6; keep a margin. */
	private static final double MAX_ALPHA = 0.16;

	private final int originX, originY, originZ;
	private final int nx, ny, nz;
	private final double decay, emission;
	private final int substeps;
	private final double alpha;   // D * dt / dx^2 per substep
	private final boolean[] solid;
	private double[] c, next;

	public SmellField(int originX, int originY, int originZ, int nx, int ny, int nz,
					  double diffusion, double decay, double emission) {
		if (nx < 1 || ny < 1 || nz < 1 || diffusion < 0 || decay < 0 || decay >= 1) {
			throw new IllegalArgumentException("invalid smell parameters");
		}
		this.originX = originX;
		this.originY = originY;
		this.originZ = originZ;
		this.nx = nx;
		this.ny = ny;
		this.nz = nz;
		this.decay = decay;
		this.emission = emission;
		this.substeps = Math.max(1, (int) Math.ceil(diffusion / MAX_ALPHA));
		this.alpha = diffusion / substeps;
		this.solid = new boolean[nx * ny * nz];
		this.c = new double[nx * ny * nz];
		this.next = new double[nx * ny * nz];
	}

	public int nx() {
		return nx;
	}

	public int ny() {
		return ny;
	}

	public int nz() {
		return nz;
	}

	public int originY() {
		return originY;
	}

	public int substeps() {
		return substeps;
	}

	public boolean contains(int x, int y, int z) {
		return index(x, y, z) >= 0;
	}

	/** Marks the block at world (x, y, z) solid (blocks smell, holds none) or air. Outside the box: ignored. */
	public void setSolid(int x, int y, int z, boolean isSolid) {
		int idx = index(x, y, z);
		if (idx >= 0) {
			solid[idx] = isSolid;
			if (isSolid) {
				c[idx] = 0;
			}
		}
	}

	public boolean isSolid(int x, int y, int z) {
		int idx = index(x, y, z);
		return idx >= 0 && solid[idx];
	}

	/** Advances one game tick with the given source positions (world coordinates). */
	public void step(List<Vec3> sources) {
		for (Vec3 s : sources) {
			int x = floor(s.x), y = floor(s.y), z = floor(s.z);
			int idx = index(x, y, z);
			if (idx >= 0 && solid[idx]) {
				idx = index(x, y + 1, z); // a solid food block smells from its top
			}
			if (idx >= 0 && !solid[idx]) {
				c[idx] += emission;
			}
		}
		int sy = nx, sz = nx * ny;
		for (int s = 0; s < substeps; s++) {
			for (int k = 0; k < nz; k++) {
				for (int j = 0; j < ny; j++) {
					int row = (k * ny + j) * nx;
					for (int i = 0; i < nx; i++) {
						int idx = row + i;
						if (solid[idx]) {
							next[idx] = 0;
							continue;
						}
						double center = c[idx];
						// No-flux: a missing or solid neighbour contributes the centre value (zero gradient).
						double sum = (i > 0 && !solid[idx - 1] ? c[idx - 1] : center)
							+ (i < nx - 1 && !solid[idx + 1] ? c[idx + 1] : center)
							+ (j > 0 && !solid[idx - sy] ? c[idx - sy] : center)
							+ (j < ny - 1 && !solid[idx + sy] ? c[idx + sy] : center)
							+ (k > 0 && !solid[idx - sz] ? c[idx - sz] : center)
							+ (k < nz - 1 && !solid[idx + sz] ? c[idx + sz] : center);
						next[idx] = center + alpha * (sum - 6 * center);
					}
				}
			}
			double[] t = c;
			c = next;
			next = t;
		}
		if (decay > 0) {
			double keep = 1.0 - decay;
			for (int idx = 0; idx < c.length; idx++) {
				c[idx] *= keep;
			}
		}
	}

	/**
	 * Trilinear sample at a world position (cell values live at block centres; clamped to the box). Solid cells are
	 * left out and the weights renormalised, so a nose next to a wall reads the air beside it.
	 */
	public double sample(double x, double y, double z) {
		double gx = clamp(x - originX - 0.5, nx - 1);
		double gy = clamp(y - originY - 0.5, ny - 1);
		double gz = clamp(z - originZ - 0.5, nz - 1);
		int i0 = (int) Math.floor(gx), j0 = (int) Math.floor(gy), k0 = (int) Math.floor(gz);
		double fx = gx - i0, fy = gy - j0, fz = gz - k0;
		double value = 0, weight = 0;
		for (int dk = 0; dk <= 1; dk++) {
			int k = Math.min(k0 + dk, nz - 1);
			double wz = dk == 0 ? 1 - fz : fz;
			for (int dj = 0; dj <= 1; dj++) {
				int j = Math.min(j0 + dj, ny - 1);
				double wy = dj == 0 ? 1 - fy : fy;
				for (int di = 0; di <= 1; di++) {
					int i = Math.min(i0 + di, nx - 1);
					double w = (di == 0 ? 1 - fx : fx) * wy * wz;
					int idx = (k * ny + j) * nx + i;
					if (w > 0 && !solid[idx]) {
						value += w * c[idx];
						weight += w;
					}
				}
			}
		}
		return weight > 0 ? value / weight : 0;
	}

	public double total() {
		double sum = 0;
		for (double v : c) {
			sum += v;
		}
		return sum;
	}

	/** Value of the cell at world block (x, y, z); 0 outside the box. */
	public double get(int x, int y, int z) {
		int idx = index(x, y, z);
		return idx >= 0 ? c[idx] : 0;
	}

	private int index(int x, int y, int z) {
		int i = x - originX, j = y - originY, k = z - originZ;
		if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) {
			return -1;
		}
		return (k * ny + j) * nx + i;
	}

	private static double clamp(double v, int max) {
		return Math.max(0, Math.min(max, v));
	}

	private static int floor(double v) {
		return (int) Math.floor(v);
	}
}
