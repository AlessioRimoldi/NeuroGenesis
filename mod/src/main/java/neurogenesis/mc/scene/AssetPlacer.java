package neurogenesis.mc.scene;

import java.util.Optional;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.SectionPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Rotation;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkGenerator;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.densityfunction.SamplerContext;
import net.minecraft.world.level.levelgen.feature.Feature;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.Structure;
import net.minecraft.world.level.levelgen.structure.StructureStart;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructurePlaceSettings;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplate;

import neurogenesis.mc.proto.v1.Asset;

/** Places scene assets the way vanilla's {@code /fill} and {@code /place feature|structure|template} do. */
public final class AssetPlacer {
	private AssetPlacer() {
	}

	/** Rejects unknown ids and bad sizes before anything in the world is changed. */
	public static void validate(Asset asset, MinecraftServer server) {
		switch (asset.getKindCase()) {
			case BOX -> {
				ArenaSpec.block(asset.getBox().getBlock());
				var s = asset.getBox().getSize();
				if (s.getX() < 1 || s.getY() < 1 || s.getZ() < 1 || s.getX() > 256 || s.getY() > 256 || s.getZ() > 256) {
					throw new IllegalArgumentException("box sizes must be 1-256");
				}
			}
			case FEATURE -> feature(server, asset.getFeature().getId());
			case STRUCTURE -> structure(server, asset.getStructure().getId());
			case TEMPLATE -> {
				Identifier id = SceneSpec.parseId(asset.getTemplate().getId(), "template");
				if (server.getStructureTemplateManager().get(id).isEmpty()) {
					throw new IllegalArgumentException("unknown structure template " + id);
				}
			}
			case ENTITY -> {
				Identifier id = SceneSpec.parseId(asset.getEntity().getId(), "entity");
				BuiltInRegistries.ENTITY_TYPE.getOptional(id).orElseThrow(() -> new IllegalArgumentException("unknown entity " + id));
			}
			default -> throw new IllegalArgumentException("asset without a kind");
		}
		if (asset.getPlacement().getCount() > 1000) {
			throw new IllegalArgumentException("at most 1000 copies of an asset");
		}
	}

	/**
	 * Places one copy at {@code pos}; false if it did not fit (a feature or structure can refuse a spot). Boxes,
	 * structures and templates are cut at {@code limit} (the blocks the next reset restores), so nothing they place
	 * outlives the episode; features are small enough for the margin around the region (trees, lakes, ores).
	 */
	public static boolean place(ServerLevel level, Asset asset, BlockPos pos, long seed, BoundingBox limit) {
		RandomSource random = RandomSource.create(seed);
		return switch (asset.getKindCase()) {
			case BOX -> box(level, asset, pos, limit);
			case FEATURE -> feature(level.getServer(), asset.getFeature().getId()).value()
				.place(level, level.getChunkSource().getGenerator(), random, pos);
			case STRUCTURE -> structure(level, structure(level.getServer(), asset.getStructure().getId()), pos, seed, limit);
			case TEMPLATE -> template(level, asset, pos, random, limit);
			case ENTITY -> BuiltInRegistries.ENTITY_TYPE.getValue(Identifier.parse(asset.getEntity().getId()))
				.spawn(level, pos, EntitySpawnReason.COMMAND) != null;
			default -> false;
		};
	}

	private static boolean box(ServerLevel level, Asset asset, BlockPos min, BoundingBox limit) {
		var box = asset.getBox();
		BlockState state = ArenaSpec.block(box.getBlock()).defaultBlockState();
		var s = box.getSize();
		BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
		for (int dx = 0; dx < s.getX(); dx++) {
			for (int dy = 0; dy < s.getY(); dy++) {
				for (int dz = 0; dz < s.getZ(); dz++) {
					boolean shell = dx == 0 || dy == 0 || dz == 0 || dx == s.getX() - 1 || dy == s.getY() - 1 || dz == s.getZ() - 1;
					if (box.getHollow() && !shell) {
						continue;
					}
					pos.setWithOffset(min, dx, dy, dz);
					if (level.isInValidBounds(pos) && limit.isInside(pos)) {
						level.setBlock(pos, state, Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE);
					}
				}
			}
		}
		return true;
	}

	private static boolean structure(ServerLevel level, Holder.Reference<Structure> holder, BlockPos pos, long seed,
									 BoundingBox limit) {
		ChunkGenerator generator = level.getChunkSource().getGenerator();
		RandomState randomState = level.getChunkSource().randomState();
		StructureStart start = holder.value().generate(holder, level.dimension(), level.registryAccess(), generator,
			generator.getBiomeSource(), randomState.createClimateSampler(SamplerContext.EMPTY_UNCACHED), randomState,
			level.getStructureTemplateManager(), seed, ChunkPos.containing(pos), 0, level, b -> true);
		if (!start.isValid()) {
			return false;
		}
		BoundingBox bb = start.getBoundingBox();
		ChunkPos min = new ChunkPos(SectionPos.blockToSectionCoord(bb.minX()), SectionPos.blockToSectionCoord(bb.minZ()));
		ChunkPos max = new ChunkPos(SectionPos.blockToSectionCoord(bb.maxX()), SectionPos.blockToSectionCoord(bb.maxZ()));
		RandomSource random = RandomSource.create(seed);
		ChunkPos.rangeClosed(min, max).forEach(c -> {
			if (!limit.isInside(c.getMinBlockX(), limit.minY(), c.getMinBlockZ())) {
				return; // a chunk the next reset would not restore (limit is whole chunks)
			}
			level.getChunk(c.x(), c.z()); // load chunks the structure reaches beyond the region (within the margin)
			start.placeInChunk(level, level.structureManager(), generator, random,
				new BoundingBox(c.getMinBlockX(), level.getMinY(), c.getMinBlockZ(), c.getMaxBlockX(), level.getMaxY() + 1, c.getMaxBlockZ()), c);
		});
		return true;
	}

	private static boolean template(ServerLevel level, Asset asset, BlockPos pos, RandomSource random, BoundingBox limit) {
		Optional<StructureTemplate> template = level.getStructureTemplateManager().get(Identifier.parse(asset.getTemplate().getId()));
		if (template.isEmpty()) {
			return false;
		}
		Rotation rotation = switch (asset.getTemplate().getRotation()) {
			case ROTATION_CLOCKWISE_90 -> Rotation.CLOCKWISE_90;
			case ROTATION_180 -> Rotation.CLOCKWISE_180;
			case ROTATION_COUNTERCLOCKWISE_90 -> Rotation.COUNTERCLOCKWISE_90;
			case ROTATION_RANDOM -> Rotation.getRandom(random);
			default -> Rotation.NONE;
		};
		StructurePlaceSettings settings = new StructurePlaceSettings().setRotation(rotation).setBoundingBox(limit);
		return template.get().placeInWorld(level, pos, pos, settings, random, Block.UPDATE_CLIENTS);
	}

	private static Holder.Reference<Feature> feature(MinecraftServer server, String id) {
		ResourceKey<Feature> key = ResourceKey.create(Registries.FEATURE, SceneSpec.parseId(id, "feature"));
		return server.registryAccess().lookupOrThrow(Registries.FEATURE).get(key)
			.orElseThrow(() -> new IllegalArgumentException("unknown feature " + id));
	}

	private static Holder.Reference<Structure> structure(MinecraftServer server, String id) {
		ResourceKey<Structure> key = ResourceKey.create(Registries.STRUCTURE, SceneSpec.parseId(id, "structure"));
		return server.registryAccess().lookupOrThrow(Registries.STRUCTURE).get(key)
			.orElseThrow(() -> new IllegalArgumentException("unknown structure " + id));
	}
}
