package neurogenesis.mc.input;

import java.util.ArrayList;
import java.util.List;

import org.jspecify.annotations.Nullable;

import neurogenesis.mc.proto.v1.AgentAction;
import neurogenesis.mc.proto.v1.ClickSlot;
import neurogenesis.mc.proto.v1.InventoryAction;
import neurogenesis.mc.proto.v1.PlaceRecipe;

/**
 * The keys an agent holds for the current step, the step's camera turn (spread over its ticks, like a mouse moving
 * while the keys are held) and one-shot actions consumed on the step's first tick.
 */
public final class AgentInput {
	public boolean forward, back, left, right, jump, sneak, sprint, attack, use;

	private float cameraYawLeft, cameraPitchLeft;
	private int cameraTicksLeft;
	public int hotbar;
	public boolean drop, dropStack, swapHands;
	public InventoryAction inventory = InventoryAction.INVENTORY_NONE;
	public final List<ClickSlot> clicks = new ArrayList<>();
	public final List<PlaceRecipe> recipes = new ArrayList<>();
	private boolean oneShotsPending;

	/** Sets the input for a step of {@code ticks} ticks (at least 1). */
	public void set(AgentAction a, int ticks) {
		forward = a.getForward();
		back = a.getBack();
		left = a.getLeft();
		right = a.getRight();
		jump = a.getJump();
		sneak = a.getSneak();
		sprint = a.getSprint();
		attack = a.getAttack();
		use = a.getUse();
		cameraYawLeft = a.getCameraDyaw();
		cameraPitchLeft = a.getCameraDpitch();
		cameraTicksLeft = cameraYawLeft != 0 || cameraPitchLeft != 0 ? Math.max(1, ticks) : 0;
		hotbar = a.getHotbar();
		drop = a.getDrop();
		dropStack = a.getDropStack();
		swapHands = a.getSwapHands();
		inventory = a.getInventory();
		clicks.clear();
		clicks.addAll(a.getClicksList());
		recipes.clear();
		recipes.addAll(a.getRecipesList());
		oneShotsPending = true;
	}

	public void releaseAll() {
		forward = back = left = right = jump = sneak = sprint = attack = use = false;
		cameraYawLeft = cameraPitchLeft = 0;
		cameraTicksLeft = 0;
		clearOneShots();
	}

	/**
	 * Takes this tick's share of the step's camera turn as {yaw, pitch} in degrees, or null if there is none. The
	 * turn is split evenly over the step's ticks, and the last tick takes what is left, so the total is exact.
	 */
	public float @Nullable [] takeCameraSlice() {
		if (cameraTicksLeft == 0) {
			return null;
		}
		float yaw = cameraYawLeft / cameraTicksLeft;
		float pitch = cameraPitchLeft / cameraTicksLeft;
		if (--cameraTicksLeft == 0) {
			yaw = cameraYawLeft;
			pitch = cameraPitchLeft;
		}
		cameraYawLeft -= yaw;
		cameraPitchLeft -= pitch;
		return new float[] {yaw, pitch};
	}

	public boolean hasOneShots() {
		return oneShotsPending;
	}

	public void clearOneShots() {
		hotbar = 0;
		drop = dropStack = swapHands = false;
		inventory = InventoryAction.INVENTORY_NONE;
		clicks.clear();
		recipes.clear();
		oneShotsPending = false;
	}
}
