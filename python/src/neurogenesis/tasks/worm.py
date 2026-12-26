from neurogenesis.envs.managers import (ObsTerm, 
                                        ObsGroup, 
                                        ObservationCfg,
                                        ActTerm,
                                        ActionCfg,
                                        RewTerm,
                                        RewardCfg)
from neurogenesis.envs.mdp.observations import smell, food
from neurogenesis.envs.mdp.actions import keys, camera
from neurogenesis.envs.mdp.rewards import picked_up

WORM_ACTIONS = ActionCfg(
    terms={
        "move":ActTerm(
            func=keys,
        ),
        "turn":ActTerm(
            func=camera,
            clip=(-1,1)
        )
    }
)

WORM_REWARDS = RewardCfg(
    terms={
        "picked_up": RewTerm(
            func=picked_up,
            weight=1.0,
            rate=False,
        )
    }
)

WORM_OBSERVATIONS = ObservationCfg(
    groups={
        "policy": ObsGroup(
            terms={
                "smell": ObsTerm(
                    func=smell,
                ),
                "food": ObsTerm(
                    func=food,
                    scale=0.05,
                    clip=(0,20)
                ),
            }
        )

    }
)