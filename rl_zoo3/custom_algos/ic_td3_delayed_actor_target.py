from rl_zoo3.custom_algos.ic_td3 import ICTD3


class ICTD3DelayedActorTarget(ICTD3):
    """IC-TD3 with an actor target update at every second critic target update."""

    _actor_target_update_period = 2

    def _setup_model(self) -> None:
        super()._setup_model()
        if self.actor_target.features_extractor is self.critic_target.features_extractor:
            raise ValueError("Delayed actor target updates require separate actor and critic target feature extractors")
