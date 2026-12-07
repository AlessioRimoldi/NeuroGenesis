package neurogenesis.mc.mixin;

import net.minecraft.world.level.LevelAccessor;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.levelgen.WorldOptions;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import neurogenesis.mc.scene.SceneManager;

/** Structure pieces are placed per scene level (GeneratedScene.structures), matching StructureGenerationMixin. */
@Mixin(StructureManager.class)
public abstract class StructureManagerMixin {
	@Shadow
	@Final
	private LevelAccessor level;
	@Shadow
	@Final
	private WorldOptions worldOptions;

	@Inject(method = "shouldGenerateStructures", at = @At("HEAD"), cancellable = true)
	private void ng$perLevelStructures(CallbackInfoReturnable<Boolean> cir) {
		if (level instanceof WorldGenLevel worldGen) {
			cir.setReturnValue(SceneManager.structuresEnabled(worldGen.getLevel(), worldOptions.generateStructures()));
		}
	}
}
