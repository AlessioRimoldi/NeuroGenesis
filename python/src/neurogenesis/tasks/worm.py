from neurogenesis.envs.managers import ObsTerm, ObsGroup, ObservationCfg
from neurogenesis.envs.mdp.observations import smell, food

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