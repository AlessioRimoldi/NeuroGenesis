from neurogenesis.envs.managers import (ObsTerm, 
                                        ObsGroup, 
                                        ObservationCfg,
                                        ActTerm,
                                        ActionCfg,
                                        RewTerm,
                                        RewardCfg,
                                        DoneTerm,
                                        TerminationCfg)
from neurogenesis.envs.mdp.observations import smell, food
from neurogenesis.envs.mdp.actions import keys, camera
from neurogenesis.envs.mdp.rewards import picked_up
from neurogenesis.envs.mdp.terminations import time_out, died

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

WORM_TERMINATIONS = TerminationCfg(
    terms={
        "time_out":DoneTerm(
            func=time_out,
            time_out=True
        ),
        "died": DoneTerm(
            func=died,
        ),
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