"""Fresh calibration service with exposure checks before durable dispatch."""
import copy
from .wsp_service import ForwardService


class CalibrationService(ForwardService):
    def __init__(self, *args, registry, episode_mapping, **kwargs):
        super().__init__(*args, **kwargs)
        self.registry = registry
        self.episode_mapping = copy.deepcopy(episode_mapping)
        self.catalog = copy.deepcopy(self.catalog)
        for identity, item in self.catalog.items():
            episode = self.episode_mapping[identity]
            row = self.registry.practice(episode)
            if item['kind'] == 'rollout':
                for key in ('environment_seed', 'flow_seed'):
                    if item['case'][key] != row[key]:
                        raise ValueError('catalog/registry seed mismatch')

    def dispatch(self, request_id, request):
        for identity in request.get('case_ids', []):
            self.registry.practice(self.episode_mapping[identity])
        return super().dispatch(request_id, request)
