package neurogenesis.mc.scene;

import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;

import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;
import org.jspecify.annotations.Nullable;

import neurogenesis.mc.proto.v1.FoodConfig;

/** Places food (item entities or blocks) on standable spots in the region and replaces eaten food if configured. */
public final class FoodSpawner {
	private final List<ItemEntity> items = new ArrayList<>();
	private final List<BlockPos> blocks = new ArrayList<>();
	private final List<Integer> respawnTimers = new ArrayList<>();
	private @Nullable FoodConfig config;
	private Region region = new Region(0, 0, 1, 1);
	private SplittableRandom rng = new SplittableRandom(0);
	private List<Vec3> avoid = List.of();
	private @Nullable Item item;
	private @Nullable BlockState block;

	public void reset(ServerLevel level, SceneSpec spec, SplittableRandom rng, List<Vec3> avoid) {
		this.config = spec.food();
		this.region = spec.region();
		this.rng = rng;
		this.avoid = avoid;
		items.clear();
		blocks.clear();
		respawnTimers.clear();
		if (config.getKind() == FoodConfig.Kind.KIND_BLOCK) {
			block = BuiltInRegistries.BLOCK.getValue(spec.foodId()).defaultBlockState();
			item = null;
		} else {
			item = BuiltInRegistries.ITEM.getValue(spec.foodId());
			block = null;
		}
		for (int i = 0; i < config.getCount(); i++) {
			place(level);
		}
	}

	/** Call once per tick: notices eaten food and schedules/places replacements. */
	public void tick(ServerLevel level) {
		if (config == null) {
			return;
		}
		items.removeIf(ItemEntity::isRemoved);
		if (block != null) {
			blocks.removeIf(pos -> level.getBlockState(pos).getBlock() != block.getBlock());
		}
		if (config.getRespawn()) {
			int present = items.size() + blocks.size() + respawnTimers.size();
			for (int i = present; i < config.getCount(); i++) {
				respawnTimers.add((int) config.getRespawnDelay());
			}
			for (int i = respawnTimers.size() - 1; i >= 0; i--) {
				int t = respawnTimers.get(i) - 1;
				if (t <= 0) {
					respawnTimers.remove(i);
					place(level);
				} else {
					respawnTimers.set(i, t);
				}
			}
		}
	}

	/** Current smell sources (centre of each food item or block). */
	public List<Vec3> sources() {
		List<Vec3> out = new ArrayList<>(items.size() + blocks.size());
		for (ItemEntity e : items) {
			if (!e.isRemoved()) {
				out.add(e.position());
			}
		}
		for (BlockPos p : blocks) {
			out.add(Vec3.atBottomCenterOf(p));
		}
		return out;
	}

	private void place(ServerLevel level) {
		for (int attempt = 0; attempt < 20; attempt++) {
			Vec3 p = SpawnFinder.randomSpot(level, region, rng, avoid, config.getMinDist(), 50);
			if (p == null) {
				return;
			}
			BlockPos pos = BlockPos.containing(p);
			if (block != null) {
				if (!block.canSurvive(level, pos)) {
					continue;
				}
				level.setBlockAndUpdate(pos, block);
				blocks.add(pos);
			} else {
				ItemEntity e = new ItemEntity(level, p.x, p.y + 0.1, p.z, new ItemStack(item));
				e.setDeltaMovement(Vec3.ZERO);
				e.setNoPickUpDelay();
				e.setUnlimitedLifetime();
				level.addFreshEntity(e);
				items.add(e);
			}
			return;
		}
	}
}
