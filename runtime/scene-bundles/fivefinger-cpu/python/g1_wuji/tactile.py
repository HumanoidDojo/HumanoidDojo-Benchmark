"""DexTaG-style virtual tactile mapping for the current Wuji V1.

643 samples/hand -> 24x32 map (431 populated cells). The v2 adaptation
redistributes proximal/intermediate samples over current palmar half-surfaces;
palm and fingertip patches retain their original projection. Geometry-only
calibration, never fitted to trajectory contacts. This is a MuJoCo contact-depth
proxy, not the Genesis SDF backend or a calibrated hardware sensor model.
"""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter

ASSETS=Path(__file__).resolve().parent/'tactile_assets'


def source_transforms():
    root=ET.parse(ASSETS/'source_hand.urdf').getroot()
    frames={'palm_link':np.eye(4)}
    joints=root.findall('joint')
    for _ in range(10):
        for j in joints:
            parent=j.find('parent').get('link');child=j.find('child').get('link')
            if parent not in frames or child in frames:continue
            o=j.find('origin');t=np.eye(4)
            if o is not None:
                t[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
                t[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
            frames[child]=frames[parent]@t
    return frames


def closest_surface(point,triangles,return_index=False):
    """Closest point on a triangle soup, with its outward hull normal."""
    a,b,c=triangles[:,0],triangles[:,1],triangles[:,2]
    ab,ac=b-a,c-a;n=np.cross(ab,ac);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-15)
    projected=point-np.sum((point-a)*n,axis=1)[:,None]*n
    v=projected-a;d00=np.sum(ab*ab,axis=1);d01=np.sum(ab*ac,axis=1);d11=np.sum(ac*ac,axis=1)
    denom=np.maximum(d00*d11-d01*d01,1e-20)
    u=(d11*np.sum(v*ab,axis=1)-d01*np.sum(v*ac,axis=1))/denom
    w=(d00*np.sum(v*ac,axis=1)-d01*np.sum(v*ab,axis=1))/denom
    interior=(u>=0)&(w>=0)&(u+w<=1)
    choices=[np.where(interior[:,None],projected,np.inf)]
    for x,y in [(a,b),(b,c),(c,a)]:
        edge=y-x;t=np.clip(np.sum((point-x)*edge,axis=1)/np.maximum(np.sum(edge*edge,axis=1),1e-20),0,1)
        choices.append(x+t[:,None]*edge)
    points=np.stack(choices);dist=np.sum((points-point)**2,axis=-1)
    k,i=np.unravel_index(np.argmin(dist),dist.shape)
    result=(points[k,i],n[i],float(np.sqrt(dist[k,i])))
    return (*result,int(i)) if return_index else result


class FullHandTactile:
    def __init__(self,model,stiffness=2000.,patch_radius=.004,alignment="surface_chart"):
        self.model=model;self.stiffness=stiffness;self.patch_radius=patch_radius
        if alignment not in ("surface_chart","legacy"):raise ValueError(alignment)
        self.alignment=alignment;self.surfaces={};self.charts={};self.original_local=[]
        if stiffness<=0 or patch_radius<=0:raise ValueError('Positive sensor parameters required')
        raw=json.loads((ASSETS/'tactile_pixel_mapping_v5.json').read_text())
        frames=source_transforms();zero=mujoco.MjData(model)
        for j in range(model.njnt):
            if (model.joint(j).name or '').startswith(('left_finger','right_finger')):
                zero.qpos[model.jnt_qposadr[j]]=0
        mujoco.mj_kinematics(model,zero)
        self.robot=np.zeros(model.nbody,bool)
        pelvis=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'g1_pelvis')
        for b in range(1,model.nbody):
            self.robot[b]=(b==pelvis) or self.robot[model.body_parentid[b]] or model.body(b).name.startswith(('left_palm','right_palm'))
        self.points=[];self.normals=[];self.bodies=[];self.geoms=[];self.pixels=[];self.sides=[];self.links=[];self.projection=[];self.global_indices=[]
        for side in ('left','right'):
            palm=model.body(f'{side}_palm_link').id;rp=zero.xmat[palm].reshape(3,3);pp=zero.xpos[palm]
            mirror=np.diag([1,-1,1]) if side=='left' else np.eye(3)
            for link,entries in raw['per_link_mapping'].items():
                bid=model.body(f'{side}_{link}').id;rb=zero.xmat[bid].reshape(3,3)
                triangles=[];tri_geoms=[]
                for g in range(model.ngeom):
                    if model.geom_bodyid[g]!=bid or not(model.geom_contype[g] or model.geom_conaffinity[g]):continue
                    if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:raise ValueError('Expected Wuji mesh collider')
                    mesh=model.geom_dataid[g];adr=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh]
                    verts=model.mesh_vert[adr:adr+count].astype(float)
                    verts=verts@zero.geom_xmat[g].reshape(3,3).T+zero.geom_xpos[g]
                    verts=(verts-zero.xpos[bid])@rb
                    hull=ConvexHull(verts);tri=verts[hull.simplices].copy()
                    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
                    flip=np.sum(normal*hull.equations[:,:3],axis=1)<0
                    tri[flip]=tri[flip][:,[0,2,1]]
                    triangles.extend(tri);tri_geoms.extend([g]*len(tri))
                triangles=np.array(triangles)
                if not len(triangles):raise ValueError(f'No physical surface for {side}_{link}')
                self.surfaces[bid]=(triangles,np.asarray(tri_geoms))
                for _,item in sorted(entries.items(),key=lambda x:int(x[0])):
                    p=np.array(item['local_pos']);t=frames[link]
                    palm_point=mirror@(t[:3,:3]@p+t[:3,3])
                    local=(rp@palm_point+pp-zero.xpos[bid])@rb
                    projected,normal,distance,triangle_index=closest_surface(local,triangles,True)
                    self.original_local.append(local)
                    # Select a physical geom at the projected sample location.
                    g=tri_geoms[triangle_index]
                    self.points.append(projected);self.normals.append(normal);self.bodies.append(bid)
                    self.geoms.append(g);self.pixels.append(item['pixel']);self.sides.append(side)
                    self.links.append(link);self.projection.append(distance);self.global_indices.append(item['global_idx'])
        self.points=np.array(self.points);self.normals=np.array(self.normals);self.bodies=np.array(self.bodies)
        self.geoms=np.array(self.geoms);self.pixels=np.array(self.pixels);self.sides=np.array(self.sides)
        self.side_idx=np.array([0 if s=='left' else 1 for s in self.sides])
        lookup={(side,g):i for i,(side,g) in enumerate(zip(self.sides,self.global_indices))}
        self.flat=[];self.gather=[]
        for s,side in enumerate(('left','right')):
            for pixel,indices in raw['pixel_to_points'].items():
                row,col=map(int,pixel.split(','))
                for g in indices:
                    self.flat.append(s*768+row*32+col);self.gather.append(lookup[(side,g)])
        self.flat=np.array(self.flat);self.gather=np.array(self.gather)
        self.counts=np.bincount(self.flat,minlength=1536).reshape(2,24,32)
        self.valid=self.counts>0
        assert len(self.points)==1286 and np.all(self.valid.sum((1,2))==431)
        self.by_body={int(b):np.flatnonzero(self.bodies==b) for b in np.unique(self.bodies)}
        self.original_local=np.asarray(self.original_local)
        self.legacy_points=self.points.copy()
        if alignment=="surface_chart":self._align_surface_charts()

    @staticmethod
    def _section(triangles,z):
        # Intersect the actual collision hulls with a transverse plane.
        edges=triangles[:,[[0,1],[1,2],[2,0]],:].reshape(-1,2,3)
        dz=edges[:,1,2]-edges[:,0,2]
        good=(abs(dz)>1e-12)&((edges[:,0,2]-z)*(edges[:,1,2]-z)<=0)
        edges=edges[good];dz=dz[good]
        points=edges[:,0,:2]+((z-edges[:,0,2])/dz)[:,None]*(edges[:,1,:2]-edges[:,0,:2])
        points=np.unique(np.round(points,10),axis=0)
        hull=ConvexHull(points)
        return points[hull.vertices].mean(0),hull.equations

    def _align_surface_charts(self):
        """Redistribute the original pattern over the current palmar half-surface.

        Geometry-only calibration: no trajectory/contact observations are used.
        This intentionally expands the old soft-pad footprint to the finger's
        palmar half-cylinder, including lateral edges, but excludes its dorsum.
        """
        for body,idx in self.by_body.items():
            if self.links[idx[0]]=='palm_link' or self.links[idx[0]].endswith('link4'):continue
            triangles,geoms=self.surfaces[body]
            source=self.original_local[idx]
            front=np.median(self.normals[idx,:2],axis=0)
            front/=np.linalg.norm(front)
            tangent=np.array([-front[1],front[0]])
            lateral=source[:,:2]@tangent
            u=(lateral-lateral.min())/max(np.ptp(lateral),1e-9)
            v=(source[:,2]-source[:,2].min())/max(np.ptp(source[:,2]),1e-9)
            # Proximal/intermediate links stop at the next articulation.
            children=np.flatnonzero(self.model.body_parentid==body)
            finger_children=[c for c in children if 'finger' in (self.model.body(c).name or '')]
            high=float(max(self.model.body_pos[c,2] for c in finger_children)) if finger_children else float(triangles[:,:,2].max()-.0002)
            low=max(0.,float(triangles[:,:,2].min()+.0002))
            uv=np.column_stack([u,v]);centers=[]
            for j,(angle,z) in enumerate(zip((u-.5)*np.pi,low+v*(high-low))):
                center,planes=self._section(triangles,z)
                direction=front*np.cos(angle)+tangent*np.sin(angle)
                denom=planes[:,:2]@direction
                distances=-(planes[:,:2]@center+planes[:,2])/np.where(denom>1e-12,denom,np.nan)
                radius=np.nanmin(distances)
                p=np.r_[center+radius*direction,z]
                projected,normal,_,tri=closest_surface(p,triangles,True)
                i=idx[j];self.points[i]=projected;self.normals[i]=normal;self.geoms[i]=geoms[tri]
                centers.append(center)
            self.charts[body]=dict(front=front,tangent=tangent,low=low,high=high,uv=uv,
                triangulation=Delaunay(uv),triangles=triangles,geoms=geoms)

    def _chart_weights(self,body,point,penetration,geom):
        chart=self.charts[body];triangles=chart['triangles']
        # Restrict to the actual contact geom; never jump across a second collider.
        candidates=triangles[chart['geoms']==geom]
        if not len(candidates):return None
        surface,_,distance=closest_surface(point,candidates)
        if distance>penetration+.001:return None
        z=float(surface[2]);low=chart['low'];high=chart['high']
        if z<low-.0005 or z>high+.0005:return None
        z=np.clip(z,low,high)
        center,_=self._section(triangles,z)
        radial=surface[:2]-center
        angle=np.arctan2(radial@chart['tangent'],radial@chart['front'])
        if abs(angle)>np.pi/2+1e-6:return None
        uv=np.array([angle/np.pi+.5,(z-low)/(high-low)])
        tri=chart['triangulation'];simplex=int(tri.find_simplex(uv,tol=1e-8))
        weights=np.zeros(len(chart['uv']))
        if simplex>=0:
            bary=tri.transform[simplex,:2]@(uv-tri.transform[simplex,2])
            weights[tri.simplices[simplex]]=np.maximum(0,np.r_[bary,1-bary.sum()])
        else:
            # Irregular source rows leave small corner gaps. Bound interpolation
            # to one cell in this chart, still strictly inside the palmar domain.
            delta=(chart['uv']-uv)*np.array([4.,max(1.,len(weights)/5.-1)])
            dist=np.linalg.norm(delta,axis=1);near=np.argsort(dist)[:3]
            if dist[near[0]]>1.1:return None
            w=1/np.maximum(dist[near],1e-8)**2;weights[near]=w/w.sum()
        return weights/weights.sum()

    def world_points(self,data):
        r=data.xmat[self.bodies].reshape(-1,3,3)
        return data.xpos[self.bodies]+np.einsum('nij,nj->ni',r,self.points)

    def from_contacts(self,data,records=None,*,local=False):
        """Reconstruct only robot-to-environment contact, excluding self/interhand."""
        if records is None:
            records=[(c.geom,c.pos,float(c.dist)) for c in data.contact]
        force=np.zeros(len(self.points));depth=np.zeros(len(self.points));contacts=0;covered=0
        for pair,position,distance in records:
            penetration=max(0.,-float(distance))
            if not penetration:continue
            for end,(g,other) in enumerate([(int(pair[0]),int(pair[1])),(int(pair[1]),int(pair[0]))]):
                if g<0 or other<0:continue
                b=int(self.model.geom_bodyid[g]);ob=int(self.model.geom_bodyid[other])
                if b not in self.by_body or self.robot[ob]:continue
                contacts+=1;idx=self.by_body[b]
                point=np.asarray(position)[end] if local else (np.asarray(position)-data.xpos[b])@data.xmat[b].reshape(3,3)
                if b in self.charts:
                    weight=self._chart_weights(b,point,penetration,g)
                    if weight is not None:
                        covered+=1;depth[idx]=np.maximum(depth[idx],penetration*weight)
                    continue
                delta=self.points[idx]-point
                normal_distance=np.abs(np.sum(delta*self.normals[idx],axis=1))
                tangent=np.sqrt(np.maximum(0,np.sum(delta*delta,axis=1)-normal_distance**2))
                # Restrict response to the local surface patch, not the opposite side.
                valid=(tangent<self.patch_radius)&(normal_distance<penetration+.0015)
                weight=np.where(valid,np.exp(-.5*(tangent/(self.patch_radius/2))**2),0.)
                if np.any(weight):covered+=1
                depth[idx]=np.maximum(depth[idx],penetration*weight)
        force=depth*self.stiffness
        grid=np.bincount(self.flat,weights=force[self.gather],minlength=1536).reshape(2,24,32)
        grid/=np.maximum(self.counts,1)
        display=np.empty_like(grid)
        for s in range(2):
            scaled=np.sqrt(np.clip(grid[s]/max(1.,float(grid[s].max())),0,1))
            display[s]=gaussian_filter(scaled,sigma=1.,radius=1)
            display[s,~self.valid[s]]=0
        return {'force_proxy_N':grid.astype(np.float32),'display':display.astype(np.float32),
                'sample_depth_m':depth.astype(np.float32),'contacts':contacts,'covered_contacts':covered}

    def from_archive_contacts(self, records):
        """Consume immutable solver-local records, with no live MjData access."""
        return self.from_contacts(None, [(c['geom'], c['position_body'], c['distance'])
                                         for c in records], local=True)

    def metadata(self):
        return dict(method='DexTaG layout; MuJoCo contact-depth reconstruction',alignment=self.alignment,
            alignment_detail='Geometry-only proximal/intermediate palmar half-surface charts; palm/tips retain local patches; dorsal chart hemisphere excluded' if self.charts else 'legacy nearest surface / 4 mm patches',
            upstream=json.loads((ASSETS/'SOURCE.json').read_text()),stiffness_N_per_m=self.stiffness,
            patch_radius_m=self.patch_radius,points_per_hand=643,image_shape=[24,32],valid_cells_per_hand=431,
            legacy_projection_mean_mm=float(np.mean(self.projection)*1000),legacy_projection_max_mm=float(np.max(self.projection)*1000),
            aligned_links=len(self.charts),alignment_shift_mean_mm=float(np.mean(np.linalg.norm(self.points-self.legacy_points,axis=1))*1000),
            footprint_change="proximal/intermediate palmar half-surface including lateral boundaries; not merely a rigid alignment",
            left_mapping='right anatomical layout mirrored across palm Y; not hardware-calibrated',
            excluded='robot self-contact and inter-hand contact',pressure_calibrated=False,
            pixel_area_calibrated=False,display='per-hand sqrt(clip(proxy/max(1,peak),0,1)); 3x3 Gaussian sigma1')
