package neurogenesis.mc.mixin;

import net.minecraft.util.StaticCache2D;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.status.ChunkStatusTasks;
import net.minecraft.world.level.chunk.status.ChunkStep;
import net.minecraft.world.level.chunk.status.WorldGenContext;
import net.minecraft.server.level.GenerationChunkHolder;
import net.minecraft.world.level.levelgen.WorldOptions;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

import neurogenesis.mc.scene.SceneManager;

/** Structure starts per scene level (GeneratedScene.structures) instead of the server-wide setting. */
@Mixin(ChunkStatusTasks.class)
public abstract class StructureGenerationMixin {
	@Redirect(method = "generateStructureStarts",
		at = @At(value = "INVOKE", target = "Lnet/minecraft/world/level/levelgen/WorldOptions;generateStructures()Z"))
	private static boolean ng$perLevelStructures(WorldOptions options, WorldGenContext context, ChunkStep step,
												 StaticCache2D<GenerationChunkHolder> chunks, ChunkAccess chunk) {
		return SceneManager.structuresEnabled(context.level(), options.generateStructures());
	}
}
