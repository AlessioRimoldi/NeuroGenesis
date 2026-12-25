from neurogenesis.envs.managers import (ObsTerm, 
                                        ObsGroup, 
                                        ObservationCfg,
                                        ActTerm,
                                        ActionCfg)
from neurogenesis.envs.mdp.observations import smell, food
from neurogenesis.envs.mdp.actions import keys, camera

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