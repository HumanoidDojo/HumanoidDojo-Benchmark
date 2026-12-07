"""Implement the checkpoint's margin-aware native-layout contact-depth contract."""
import json
from pathlib import Path

import numpy as np


class ContactDepth:
    def __init__(self,model,data,contract_path):
        from g1_wuji.tactile import FullHandTactile
        contract=json.loads(Path(contract_path).read_text())
        if (contract['schema'],contract['shape'],contract['d_max_m'],contract['force_input']) != (
                'wuji_margin_aware_contact_depth_v1',[2,1,24,32],.015,False):
            raise ValueError('Unsupported Wuji tactile contract')
        self.model,self.data=model,data
        self.layout=FullHandTactile(model)
        if not np.array_equal(self.layout.valid,np.asarray(contract['valid_mask'],bool)):
            raise ValueError('Native Wuji tactile layout differs from the training data')
        self.scale=contract['d_max_m']

    def sample(self):
        model,data,layout=self.model,self.data,self.layout
        depth=np.zeros(len(layout.points))
        world=None
        for contact in data.contact:
            overlap=max(0.,float(contact.includemargin-contact.dist))
            if not overlap:continue
            for geom,other in [(int(contact.geom[0]),int(contact.geom[1])),
                               (int(contact.geom[1]),int(contact.geom[0]))]:
                body=int(model.geom_bodyid[geom]);opposite=int(model.geom_bodyid[other])
                name=model.body(body).name or ''
                if layout.robot[opposite] or not name.startswith(('left_','right_')):continue
                indices=layout.by_body.get(body)
                if indices is not None:
                    point=(contact.pos-data.xpos[body])@data.xmat[body].reshape(3,3)
                    distance=np.linalg.norm(layout.points[indices]-point,axis=1)
                else:
                    # The native chart has no independent patch on some terminal links.
                    side=name.split('_')[0]
                    finger=next((f'finger{i}' for i in range(1,6) if f'finger{i}' in name),None)
                    if finger is None:continue
                    indices=np.array([i for i,(s,link) in enumerate(zip(layout.sides,layout.links))
                                      if s==side and finger in link],dtype=int)
                    if not len(indices):continue
                    if world is None:world=layout.world_points(data)
                    distance=np.linalg.norm(world[indices]-contact.pos,axis=1)
                nearest=np.argsort(distance,kind='stable')[:3]
                weights=1./np.maximum(distance[nearest],1e-9)**2
                weights/=weights.max()
                selected=indices[nearest]
                depth[selected]=np.maximum(depth[selected],overlap*weights)
        values=np.bincount(layout.flat,weights=depth[layout.gather],minlength=1536).reshape(2,24,32)
        values/=np.maximum(layout.counts,1)
        return (np.clip(values,0,self.scale)/self.scale).astype(np.float32)[:,None]
