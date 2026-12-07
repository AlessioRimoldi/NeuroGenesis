package neurogenesis.mc.sense;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

import net.minecraft.world.phys.Vec3;
import org.junit.jupiter.api.Test;

class SmellFieldTest {
	private static final List<Vec3> NONE = List.of();
	private static final int Y = 64;

	/** A field of nx x ny x nz cells with its floor cell layer at y = 64. */
	private static SmellField field(int nx, int ny, int nz, double diffusion, double decay) {
		return new SmellField(0, Y, 0, nx, ny, nz, diffusion, decay, 1);
	}

	private static void run(SmellField f, List<Vec3> sources, int ticks) {
		for (int t = 0; t < ticks; t++) {
			f.step(sources);
		}
	}

	/** A wall across x = wallX, full height of the field, with an optional one-block-wide gap at z = gapZ. */
	private static void wall(SmellField f, int wallX, int gapZ) {
		for (int y = Y; y < Y + f.ny(); y++) {
			for (int z = 0; z < f.nz(); z++) {
				if (z != gapZ) {
					f.setSolid(wallX, y, z, true);
				}
			}
		}
	}

	@Test
	void massIsConservedWithoutDecay() {
		SmellField f = field(20, 4, 20, 0.2, 0);
		List<Vec3> src = List.of(new Vec3(3.5, Y + 0.1, 4.5));
		run(f, src, 300);
		assertEquals(300.0, f.total(), 1e-6); // the box faces are no-flux: everything emitted stays inside
		run(f, NONE, 300);
		assertEquals(300.0, f.total(), 1e-6);
	}

	@Test
	void massIsConservedAroundSolidBlocks() {
		SmellField f = field(12, 3, 12, 0.3, 0);
		wall(f, 6, 2);
		run(f, List.of(new Vec3(2.5, Y + 0.5, 6.5)), 200);
		run(f, NONE, 200);
		assertEquals(200.0, f.total(), 1e-6);
	}

	@Test
	void fieldIsSymmetricAroundACentredSource() {
		SmellField f = field(21, 3, 21, 0.3, 0.01);
		run(f, List.of(new Vec3(10.5, Y + 1.5, 10.5)), 400);
		for (int d = 1; d <= 8; d++) {
			double e = f.get(10 + d, Y + 1, 10);
			assertEquals(e, f.get(10 - d, Y + 1, 10), 1e-9);
			assertEquals(e, f.get(10, Y + 1, 10 + d), 1e-9);
			assertEquals(e, f.get(10, Y + 1, 10 - d), 1e-9);
		}
	}

	@Test
	void concentrationDecreasesWithDistanceAtSteadyState() {
		SmellField f = field(41, 3, 3, 0.5, 0.005);
		run(f, List.of(new Vec3(0.5, Y + 0.5, 1.5)), 3000);
		double prev = Double.MAX_VALUE;
		for (int x = 0; x < 30; x++) {
			double v = f.get(x, Y, 1);
			assertTrue(v < prev, "monotone decrease at x=" + x);
			prev = v;
		}
		// Quasi-1-D: the decay length is sqrt(D / k) blocks per e-fold.
		double length = Math.sqrt(0.5 / 0.005);
		double ratio = f.get(20, Y, 1) / f.get(10, Y, 1);
		assertEquals(Math.exp(-10 / length), ratio, 0.05);
	}

	@Test
	void largeDiffusionIsSubSteppedAndStaysStable() {
		SmellField f = field(15, 3, 15, 2.0, 0.01);
		assertTrue(f.substeps() >= 13);
		run(f, List.of(new Vec3(7.5, Y + 1.5, 7.5)), 500);
		for (int x = 0; x < 15; x++) {
			double v = f.get(x, Y + 1, 7);
			assertTrue(v >= 0 && Double.isFinite(v));
		}
	}

	@Test
	void sampleInterpolatesBetweenCellCentres() {
		SmellField f = field(4, 2, 4, 0.0, 0.0);
		f.step(List.of(new Vec3(1.5, Y + 0.5, 1.5)));
		assertEquals(1.0, f.sample(1.5, Y + 0.5, 1.5), 1e-9);
		assertEquals(0.5, f.sample(2.0, Y + 0.5, 1.5), 1e-9);
		assertEquals(0.0, f.sample(3.5, Y + 0.5, 3.5), 1e-9);
	}

	@Test
	void sampleIgnoresSolidCells() {
		SmellField f = field(4, 2, 4, 0.0, 0.0);
		f.step(List.of(new Vec3(1.5, Y + 0.5, 1.5)));
		f.setSolid(2, Y, 1, true); // the neighbour the sample would blend with
		assertEquals(1.0, f.sample(2.0, Y + 0.5, 1.5), 1e-9);
	}

	@Test
	void closedWallBlocksSmell() {
		SmellField f = field(20, 4, 10, 0.3, 0.01);
		wall(f, 10, -1);
		run(f, List.of(new Vec3(5.5, Y + 0.5, 5.5)), 2000);
		assertTrue(f.get(5, Y, 5) > 0.1);
		assertEquals(0.0, f.get(14, Y, 5), 1e-12); // no way around: nothing at all gets through
	}

	@Test
	void gapLetsSmellThroughButWeakerThanInTheOpen() {
		List<Vec3> src = List.of(new Vec3(5.5, Y + 0.5, 5.5));
		SmellField open = field(20, 4, 11, 0.3, 0.01);
		SmellField gap = field(20, 4, 11, 0.3, 0.01);
		wall(gap, 10, 5);
		run(open, src, 2000);
		run(gap, src, 2000);
		double behindGap = gap.get(14, Y, 5);
		assertTrue(behindGap > 1e-4, "smell gets through the gap");
		assertTrue(behindGap < open.get(14, Y, 5), "but less than without the wall");
	}

	@Test
	void smellOverACliffFallsWithTheExtraPathLength() {
		// Steps up of 2 and 10 blocks. On top, the high one is ~8 blocks further along the air path, so its smell
		// should be about exp(-8 / decayLength) of the low one's (quasi-1-D channel, 3 cells wide).
		List<Vec3> src = List.of(new Vec3(3.5, Y + 0.5, 1.5));
		double length = 3.0; // blocks
		double decay = 0.3 / (length * length);
		SmellField low = field(16, 14, 3, 0.3, decay);
		SmellField high = field(16, 14, 3, 0.3, decay);
		for (int x = 8; x < 16; x++) {
			for (int z = 0; z < 3; z++) {
				for (int y = Y; y < Y + 2; y++) {
					low.setSolid(x, y, z, true);
				}
				for (int y = Y; y < Y + 10; y++) {
					high.setSolid(x, y, z, true);
				}
			}
		}
		run(low, src, 3000);
		run(high, src, 3000);
		double onLow = low.get(10, Y + 2, 1);
		double onHigh = high.get(10, Y + 10, 1);
		assertTrue(onLow > 1e-3, "smell reaches the top of a low step");
		double ratio = onHigh / onLow;
		assertTrue(ratio < 0.2 && ratio > Math.exp(-8 / length) / 3,
			"high/low = " + ratio + ", expected about " + Math.exp(-8 / length));
	}
}
