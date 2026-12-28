package neurogenesis.mc.mixin;

import java.util.function.BooleanSupplier;

import net.minecraft.server.level.ServerLevel;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import neurogenesis.mc.scene.SceneManager;

/**
 * Scene levels that are kept for later resets but are not the current scene are not simulated (see
 * {@link SceneManager#isParked}): their chunks stay loaded, so switching back stays fast, but nothing in them ticks.
 * A level with a player in it (e.g. a human watching) always ticks.
 */
@Mixin(ServerLevel.class)
public abstract class ServerLevelMixin {
	@Inject(method = "tick", at = @At("HEAD"), cancellable = true)
	private void ng$skipParkedScene(BooleanSupplier haveTime, CallbackInfo ci) {
		ServerLevel level = (ServerLevel) (Object) this;
		if (SceneManager.isParked(level) && level.players().isEmpty()) {
			ci.cancel();
		}
	}
}
