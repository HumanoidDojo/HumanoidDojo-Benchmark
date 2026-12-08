"""Measured MuJoCo predicates for the 2026-12-02 terminal-only task definitions."""
from collections import defaultdict
from functools import cached_property
import numpy as np
import mujoco as mj
import h05_binding
from o04_table_support import stable_table_support


def all_of(*values):
    if any(v is not None and not bool(v) for v in values):
        return False
    return None if any(v is None for v in values) else True


def margin(value, uncertainty=1e-6):
    return True if value > uncertainty else False if value < -uncertainty else None


BASES = {"kitchen_sink":"kitchen_sink_basin_bottom_collision","O08":"office_c385",
         "H_toy_bin":"reference_apartment_c270","H_trash":"reference_apartment_c281",
         "R08":"retail_c421","R13":"retail_c474","F12":"factory_c323","F32_bin":"factory_c632"}
TOPS = {"dining_table":"dining_table_top_collision","left_desk":"left_desk_top_collision",
        h05_binding.TABLE:h05_binding.TABLETOP,
        "living_side_table":"living_side_table_top_collision","O17__meeting_table":"office_c268",
        "S01":"office_c199","O06":"office_c184","R01":"retail_c252","R05":"retail_c303",
        "F04":"factory_c208","F02":"factory_c96","F05":"factory_c222","S21_1_15":"factory_c357"}
INSIDE = {"H02","H08","H10","O01","R01","R02","R09","I01","I02","I03"}
LIFT = {"H01","O02","R03"}


class Physics:
    def __init__(self, env, rule):
        from g1_scoring_observer import SceneScoringObserver
        self.env, self.m, self.d = env, env.model, env.data
        self.rule, self.id = h05_binding.resolve_rule(rule), rule["id"]
        self.names = self.rule["bindings"]["object_ids"]
        if self.id == "H05":
            env.task = h05_binding.resolve_task(env.task)
            top = int(self.m.geom(h05_binding.TABLETOP).id)
            if (env.task["objects"] != self.names or
                    self.m.geom_bodyid[top] != self.m.body(h05_binding.TABLE).id or
                    not (self.m.geom_contype[top] or self.m.geom_conaffinity[top])):
                raise ValueError("H05 target does not resolve to the collidable right bedroom tabletop")
        self.candidates = list(env.task.get("scoring_candidates", []))
        self.o = SceneScoringObserver(env)
        self.o.start()
        self.geo = self.o.geometry
        self.bids, self.geoms, self.cavities = {}, {}, {}
        self.robot = {b for b in range(self.m.nbody) if self.m.body(b).name.startswith("g1_")}
        self.floor = {g for g in range(self.m.ngeom) if self.m.geom_type[g] == 0 or
                      ("floor" in self.m.geom(g).name.lower() and self.m.geom_bodyid[g] not in self.robot
                       and abs(self.d.geom_xpos[g,2])<.12 and self.m.geom_size[g,0]>.5)}
        for g in range(self.m.ngeom):
            if self.m.body(int(self.m.geom_bodyid[g])).name!="Architecture" or self.m.geom_type[g]!=6:continue
            s=self.m.geom_size[g]
            if (min(s[:2])>.25 and abs(self.d.geom_xmat[g,8])>.999 and
                    abs(self.d.geom_xpos[g,2]+s[2])<.001 and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])):
                self.floor.add(g)
        self.actors = set(self.names + self.candidates)
        for n in self.actors:
            self.body(n)
        self.owners = [[] for _ in range(self.m.ngeom+1)]
        for n in self.actors:
            for g in self.ids(n):
                self.owners[g].append(n)
        if self.id == "I06":
            for g in self.o.robot_geoms:
                self.owners[g].append("@robot")
            # The final entry represents a contact without a rigid geometry.
            self._door_robot_mask = np.zeros(self.m.ngeom + 1, dtype=bool)
            self._door_robot_mask[self.o.robot_geoms] = True
            self._door_wall_mask = np.array(
                ["wall" in self.m.geom(g).name.lower() for g in range(self.m.ngeom)] + [False]
            )
        self.relevant = np.array([bool(v) for v in self.owners])
        self.relevant[-1] = True
        self.bodysets={n:{int(self.m.geom_bodyid[g]) for g in self.ids(n)} | {self.body(n)} for n in self.actors}
        self.assistances={}
        for n, bodies in self.bodysets.items():
            edges=[]
            for i in range(self.m.neq):
                if int(self.m.eq_type[i]) not in (0,1):continue
                a,b=int(self.m.eq_obj1id[i]),int(self.m.eq_obj2id[i])
                if (a in bodies) != (b in bodies):edges.append(i)
            self.assistances[n]=edges
        self.z0 = {}
        self.initial_support = {}
        self.events={}
        self.last_supported={}
        self.pose_history={}
        self.pose_spans={}
        self.initial_joint={n:self.o._joint(n) for n in self.names}
        self.coverage = {}
        self.measure_contacts()
        for n in self.names[:1]:
            if self.id in LIFT | {"H04"}:
                by=self.contacts[n]["load"]
                g=max(by,key=by.get,default=None)
                if g is not None:
                    self.initial_support[n]=g
                    self.z0[n]=float(self.extent([g],np.zeros(3),np.eye(3))[1][2])
        self.goal=None
        if self.id in {"O06","I08","I09","R10"}:
            n=self.names[-1] if self.id=="I09" else self.names[0]
            if self.id=="O06":
                lo,hi=self.o._frozen_regions[(self.names[2],"beside")]
                self.goal=((lo+hi)/2)[:2]
            else:self.goal=np.asarray(env.task["goals"]["push"][n]["position_xy"])
        self.slot=None
        if self.id=="I10":
            lo,hi=self.region(self.names[1]); self.slot=(lo+hi)/2
            b=self.body(self.names[1]); self.slot=self.d.xpos[b]+self.d.xmat[b].reshape(3,3)@self.slot
            self.slot_axes=self.d.xmat[b].reshape(3,3).copy()
        if self.id=="O10":self.initial_ink=self.o._ink()[1]["remaining_ink_area_fraction"]
        self.guard_members=[]
        self.guard_since={}
        self.guard_failed=False
        self.guard_complete=True
        self.bind_guards()
        self.eligible={}
        if self.candidates:
            for n in self.candidates:
                if self.id.startswith("I"):
                    source=self.names[2]; b=self.body(source)
                    pt=(self.d.xipos[self.body(n)]-self.d.xpos[b])@self.d.xmat[b].reshape(3,3)
                    lo,hi=self.extent(self.ids(source),self.d.xpos[b],self.d.xmat[b].reshape(3,3))
                    self.eligible[n]=bool(np.all(pt>=lo-1e-6) and np.all(pt<=hi+1e-6))
                else:
                    # Verify the two reset-declared bottom-tier stock items against their actual shelf.
                    self.eligible[n]=bool(self.initial_shelf(n))
        self.binding = dict(bodies={n:self.body(n) for n in sorted(self.actors)},
                            geometry={n:list(map(int,self.ids(n))) for n in sorted(self.actors)},
                            source_heights=self.z0, source_support=self.initial_support, candidates=self.eligible,
                            goal_xy=None if self.goal is None else self.goal.tolist(),
                            slot_world=None if self.slot is None else self.slot.tolist(),
                            guard_bodies=[self.m.body(b).name for b,_,_ in self.guard_members],
                            guard_geometry=[dict(body=self.m.body(b).name,z0=z,up0=up.tolist(),
                                                 dynamic=bool(self.m.body_dofnum[b])) for b,z,up in self.guard_members],
                            guard_coverage=self.guard_complete,
                            guard_thresholds={k:self.o.thresholds[k] for k in
                                ("neighbour_topple_cos","neighbour_drop_m","neighbour_confirm_s")})

    def body(self,n):
        if n not in self.bids:self.bids[n]=int(self.m.body(n).id)
        return self.bids[n]

    def ids(self,n):
        if n not in self.geoms:
            self.geoms[n]=tuple(int(g) for g in self.geo.ids(n)
                                if self.m.geom_contype[g] or self.m.geom_conaffinity[g])
        return self.geoms[n]

    def extent(self,ids,origin,axes):
        lows,highs=[],[]
        for g in ids:
            k=int(self.m.geom_type[g]);size=self.m.geom_size[g]
            basis=self.d.geom_xmat[g].reshape(3,3).T@axes
            center=(self.d.geom_xpos[g]-origin)@axes
            if k==7:
                mid=self.m.geom_dataid[g]; start=self.m.mesh_vertadr[mid]
                pts=self.m.mesh_vert[start:start+self.m.mesh_vertnum[mid]]@basis+center
                lows.append(pts.min(0));highs.append(pts.max(0));continue
            if k==2:radius=np.repeat(size[0],3)
            elif k==3:radius=size[0]+size[1]*np.abs(basis[2])
            elif k==4:radius=np.sqrt(np.sum((size[:,None]*basis)**2,axis=0))
            elif k==5:radius=size[0]*np.linalg.norm(basis[:2],axis=0)+size[1]*np.abs(basis[2])
            elif k==6:radius=size@np.abs(basis)
            elif k==0:radius=np.zeros(3)
            else:raise ValueError("Unsupported collision shape")
            lows.append(center-radius);highs.append(center+radius)
        if not lows:raise ValueError("No effective collision geometry")
        return np.min(lows,axis=0),np.max(highs,axis=0)

    @cached_property
    def _door_mesh_bounds(self):
        """Local bounds and one actual vertex per rigid mesh in this episode's compiled robot."""
        robot_geoms = self.o.robot_geoms
        slots = np.flatnonzero(self.m.geom_type[robot_geoms] == mj.mjtGeom.mjGEOM_MESH)
        if not len(slots):
            return None
        minima, maxima, vertices = [], [], []
        for geom in robot_geoms[slots]:
            mesh = self.m.geom_dataid[geom]
            start = self.m.mesh_vertadr[mesh]
            points = self.m.mesh_vert[start:start + self.m.mesh_vertnum[mesh]]
            minima.append(points.min(axis=0))
            maxima.append(points.max(axis=0))
            vertices.append(points[0])
        low = np.asarray(minima, dtype=np.float64)
        high = np.asarray(maxima, dtype=np.float64)
        local_scale = np.max(np.sum(np.maximum(np.abs(low), np.abs(high)), axis=1))
        return slots, low, high, np.asarray(vertices, dtype=np.float64), local_scale

    def _door_plane_minimum(self):
        door = self.o._door
        normal = door["normal"]
        origin = door["center"]
        axes = np.column_stack((door["tangent"], [0, 0, 1], normal))
        geoms = self.o.robot_geoms
        bounds = self._door_mesh_bounds
        if bounds is not None:
            slots, low, high, vertices, local_scale = bounds
            mesh_geoms = geoms[slots]
            rotations = self.d.geom_xmat[mesh_geoms].reshape(-1, 3, 3)
            directions = np.einsum("gij,i->gj", rotations, normal)
            offsets = self.d.geom_xpos[mesh_geoms] - origin
            centers = offsets @ normal
            lower = centers + np.minimum(low * directions, high * directions).sum(axis=1)
            upper = centers + np.sum(vertices * directions, axis=1)
            # A box is a lower bound; an actual vertex is an upper bound on the
            # global minimum. Retain ties and near ties for the original exact calculation.
            scale = max(1.0, local_scale + np.max(np.sum(np.abs(offsets), axis=1)))
            tolerance = 128 * np.finfo(np.float64).eps * scale
            keep = np.ones(len(geoms), dtype=bool)
            keep[slots] = ~(lower > upper.min() + tolerance)
            geoms = geoms[keep]
        return float(self.extent(geoms, origin, axes)[0][2])

    def _door_wall_penetration(self):
        contacts = self.d.contact
        distances = contacts.dist[:self.d.ncon]
        pairs = contacts.geom[:self.d.ncon][distances < -0.002]
        if not len(pairs):
            return False
        pairs = np.maximum(pairs, -1)
        wall = self._door_wall_mask[pairs].any(axis=1)
        robot = self._door_robot_mask[pairs].any(axis=1)
        return bool(np.any(wall & robot))

    def initial_shelf(self,n):
        for g,force in self.contacts[n]["load"].items():
            b=int(self.m.geom_bodyid[g]); name=self.m.body(b).name
            if name not in {"R03","R04","R05"} or force<=0:continue
            z=(self.d.geom_xpos[g]-self.d.xpos[b])@self.d.xmat[b].reshape(3,3)
            return z[2]<.35
        return False

    def bind_guards(self):
        if not self.rule["safety_guards"]:return
        if self.id in {"O04","I07"}:
            self.guard_complete=bool(self.o._neighbor_bindings) and all(r["dynamic"] for r in self.o._neighbor_bindings)
            self.guard_members=[(b,z,up) for b,z,up,_ in self.o._neighbors]
            return
        # Freeze other stock supported on the relevant shelf, including known immobile stock.
        if self.id=="R05":shelves={self.body("R05")}
        else:
            shelves={int(self.m.geom_bodyid[g]) for n in self.candidates for g in self.contacts[n]["load"]
                     if self.m.body(int(self.m.geom_bodyid[g])).name in {"R03","R04","R05"}}
        for row in self.env.catalog.get("movable",[]):
            n=row.get("body",row.get("id"))
            if n in self.actors or row.get("asset") not in {"product_box","beverage_bottle_500ml"}:continue
            b=mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_BODY,n)
            if b<0:continue
            pt=self.d.xipos[b]
            for s in shelves:
                coords=(pt-self.d.xpos[s])@self.d.xmat[s].reshape(3,3)
                lo,hi=self.extent(self.ids(self.m.body(s).name),self.d.xpos[s],self.d.xmat[s].reshape(3,3))
                if np.all(coords>=lo-.01) and np.all(coords<=hi+.01):
                    self.guard_members.append((b,float(pt[2]),self.d.xmat[b].reshape(3,3)[:,2].copy()))
                    if self.m.body_dofnum[b]==0 or not self.ids(n):self.guard_complete=False
                    break
        if not self.guard_members:self.guard_complete=False

    def guards(self,t):
        self.guard_observations={}
        for b,z,up in self.guard_members:
            cosine=float(self.d.xmat[b].reshape(3,3)[:,2]@up)
            drop=float(z-self.d.xipos[b,2])
            toppled=cosine<self.o.thresholds["neighbour_topple_cos"]
            dropped=drop>self.o.thresholds["neighbour_drop_m"]
            breach=dropped if self.id=="R05" else toppled if self.id in {"O04","I07"} else (toppled or dropped)
            if breach:
                self.guard_since.setdefault(b,t)
                self.guard_observations[self.m.body(b).name]=[cosine,drop,self.guard_since[b]]
                if t-self.guard_since[b]>=self.o.thresholds["neighbour_confirm_s"]:self.guard_failed=True
            else:self.guard_since.pop(b,None)
        return {g:False if self.guard_failed else True if self.guard_complete else None for g in self.rule["safety_guards"]}

    def measure_contacts(self):
        def empty():return dict(load=defaultdict(float),robot=defaultdict(float),bearing=defaultdict(float),
                                robot_points=[],touch=set(),unmodelled=False)
        self.contacts=defaultdict(empty)
        c=self.d.contact
        if not self.d.ncon:return
        pairs=np.asarray(c.geom)[:self.d.ncon]
        selected=np.flatnonzero((self.relevant[pairs[:,0]]|self.relevant[pairs[:,1]]) & (np.asarray(c.efc_address)>=0))
        for i in selected:
            a,b=map(int,pairs[i]); con=c[int(i)]
            wrench=np.empty(6);mj.mj_contactForce(self.m,self.d,int(i),wrench)
            normal=con.frame[:3]; force=con.frame.reshape(3,3).T@wrench[:3]
            for g,other,sign in ((a,b,-1),(b,a,1)):
                for n in self.owners[g]:
                    row=self.contacts[n]
                    if other<0:row["unmodelled"]=True;continue
                    bid=int(self.m.geom_bodyid[other])
                    if n!="@robot" and bid in self.bodysets[n]:continue
                    row["touch"].add(other)
                    if bid in self.robot:
                        body=self.m.body(bid).name
                        side="left" if "_left_" in body else "right" if "_right_" in body else "body"
                        row["robot"][side]+=max(0.,float(wrench[0]))
                        if any(w in body for w in ("hand","wrist","elbow","shoulder")):
                            row["bearing"][side]+=float(sign*force[2])
                        row["robot_points"].append((side,body,float(wrench[0])))
                    elif sign*normal[2]>=.3:row["load"][other]+=float(sign*force[2])

    def weight(self,n):return float(self.m.body_subtreemass[self.body(n)]*np.linalg.norm(self.m.opt.gravity))

    def release(self,n):
        if any(self.d.eq_active[i] for i in self.assistances.get(n,())):return False
        r=self.contacts[n]
        if r["unmodelled"]:return None
        threshold=max(.05,.1*self.weight(n))
        if any(f>=threshold for f in r["bearing"].values()):return False
        # Opposing hand contact can carry a clamped object even with little vertical hand force.
        strong=[p for p in r["robot_points"] if p[2]>=threshold]
        if strong:return None
        return True

    def stable(self,n,dest=None):
        b=self.body(n)
        va=np.empty(6);mj.mj_objectVelocity(self.m,self.d,mj.mjtObj.mjOBJ_BODY,b,va,0)
        pos=self.d.xipos[b];rot=self.d.xmat[b].reshape(3,3)
        if dest is not None:
            s=self.body(dest);vb=np.empty(6);mj.mj_objectVelocity(self.m,self.d,mj.mjtObj.mjOBJ_BODY,s,vb,0)
            va[3:]-=vb[3:]+np.cross(vb[:3],self.d.xipos[b]-self.d.xipos[s]);va[:3]-=vb[:3]
            ref=self.d.xmat[s].reshape(3,3)
            pos=(pos-self.d.xipos[s])@ref;rot=ref.T@rot
        linear,angular=float(np.linalg.norm(va[3:])),float(np.linalg.norm(va[:3]))
        self.detail[f"speed/{n}"]=[linear,angular]
        # Half-diameter bounds certify the entire pairwise envelope, even for a single velocity spike.
        key=(n,dest);now=float(self.d.time)
        start,anchor,rotation=self.pose_history.get(key,(now,pos.copy(),rot.copy()))
        drift=float(np.linalg.norm(pos-anchor));cos=float(np.clip((np.trace(rotation.T@rot)-1)/2,-1,1))
        if drift>.005 or cos<np.cos(.025):start,anchor,rotation=now,pos.copy(),rot.copy()
        self.pose_history[key]=(start,anchor,rotation)
        if linear<=.08 and angular<=.25:return True
        covered=now-start
        self.detail[f"pose_stability/{n}"]=[covered,drift,cos]
        if covered+1e-9>=self.rule["confirmation_s"]:
            self.pose_spans[key]=covered
            return True
        # A fast sample that otherwise remains within the possible pose envelope needs more evidence.
        return None if covered>0 and drift<=.01 and cos>=np.cos(.05) else False

    def region(self,dest):
        r=self.rule["bindings"]["goal_geometry_reference"].get("placement",{}).get(dest,
              self.env.task.get("goals",{}).get("placement",{}).get(dest,{}))
        return (np.asarray(r["local_min"]),np.asarray(r["local_max"])) if "local_min" in r else (None,None)

    def cavity(self,dest):
        if dest in self.cavities:return self.cavities[dest]
        b=self.body(dest);g=int(self.m.geom(BASES[dest]).id)
        lo,hi=self.region(dest)
        if lo is None:
            origin,rot=self.d.xpos[b],self.d.xmat[b].reshape(3,3)
            lo,hi=self.extent([g],origin,rot); floor=hi[2];center=(lo+hi)/2
            walls=[i for i in self.ids(dest) if i!=g and self.m.geom_bodyid[i]==b]
            if dest=="kitchen_sink":walls=[i for i in walls if any(x in self.m.geom(i).name for x in ("basin_wall","basin_end"))]
            bounds=[self.extent([i],origin,rot) for i in walls]
            faces=[]
            for a in (0,1):
                panels=[(l,h) for l,h in bounds if (h-l)[a]<.045 and (h-l)[1-a]>.06 and h[2]>floor+.015]
                left=[h[a] for l,h in panels if h[a]<center[a]]
                right=[l[a] for l,h in panels if l[a]>center[a]]
                if not left or not right:raise ValueError(f"Unbound cavity wall on {dest}")
                faces.append((max(left),min(right)))
            lo=np.array([f[0] for f in faces]+[floor])
            hi=np.array([f[1] for f in faces]+[max(h[2] for _,h in bounds)])
        self.cavities[dest]=(lo,hi,{g})
        return self.cavities[dest]

    def inside(self,n,dest):
        lo,hi,_=self.cavity(dest); b=self.body(dest)
        a,z=self.extent(self.ids(n),self.d.xpos[b],self.d.xmat[b].reshape(3,3))
        # Actual load on the base resolves sub-millimetre solver overlap at its lower boundary.
        floor=a[2]-lo[2]
        if -.002<=floor<=1e-6 and any(self.contacts[n]["load"].get(g,0)>.01 for g in self.cavity(dest)[2]):floor=.001
        clearance=float(min(*(a[:2]-lo[:2]),*(hi-z),floor))
        self.detail[f"cavity/{n}/{dest}"]=dict(lo=a.tolist(),hi=z.tolist(),margin_m=clearance)
        return margin(clearance)

    def surface(self,n,dest,gids):
        if dest=="F03":
            b=self.body(dest);lo,hi=self.conveyor_bounds
            point=(self.d.subtree_com[self.body(n)]-self.d.xpos[b])@self.d.xmat[b].reshape(3,3)
        else:
            g=next(iter(gids)); rot=self.d.geom_xmat[g].reshape(3,3)
            point=(self.d.subtree_com[self.body(n)]-self.d.geom_xpos[g])@rot
            lo,hi=-self.m.geom_size[g],self.m.geom_size[g]
        xy=margin(float(min(*(point[:2]-lo[:2]),*(hi[:2]-point[:2]))))
        reglo,reghi=self.region(dest)
        if reglo is not None and self.id in {"R05","I05","I07"}:
            b=self.body(dest)
            center=self.d.xpos[self.body(n)] if self.id=="R05" else self.d.subtree_com[self.body(n)]
            local=(center-self.d.xpos[b])@self.d.xmat[b].reshape(3,3)
            xy=all_of(xy,margin(float(min(*(local[:2]-reglo[:2]),*(reghi[:2]-local[:2])))))
        self.detail[f"surface/{n}/{dest}"]=point.tolist()
        return xy

    @cached_property
    def rollers(self):
        b=self.body("F03");return {g for g in self.ids("F03") if self.m.geom_bodyid[g]==b
              and abs(self.m.geom_pos[g,1])<.01 and self.m.geom_size[g].max()>.4 and .65<self.m.geom_pos[g,2]<.74}

    @cached_property
    def conveyor_bounds(self):
        b=self.body("F03");return self.extent(self.rollers,self.d.xpos[b],self.d.xmat[b].reshape(3,3))

    def place(self,n,dest,inside=False):
        if inside:gids=self.cavity(dest)[2]; loc=self.inside(n,dest)
        else:
            if self.id=="H04":gids={self.initial_support[n]}
            elif dest=="F03":gids=self.rollers
            else:gids={int(self.m.geom(TOPS[dest]).id)}
            loc=self.surface(n,dest,gids)
        loads=self.contacts[n]["load"]
        load=sum(loads.get(g,0.) for g in gids)
        outside=sum(max(0.,f) for g,f in loads.items() if g not in gids)
        self.detail[f"load/{n}"]=[float(load),float(outside),sorted(g for g in gids if g in loads)]
        support=load>=max(.01,.10*self.weight(n))
        if outside>max(.05,.10*self.weight(n)) and support:support=None
        released=self.release(n);stable=self.stable(n,dest);now=float(self.d.time);pair=(n,dest)
        if self.id in {"H03", "O04"} and not inside:
            object_lo,_=self.extent(self.ids(n),np.zeros(3),np.eye(3))
            _,table_hi=self.extent(gids,np.zeros(3),np.eye(3))
            support=stable_table_support(load,outside,self.weight(n),float(object_lo[2]),float(table_hi[2]))
            self.detail[f"{self.id.lower()}_stable_table_support"]=dict(object_bottom_z_m=float(object_lo[2]),table_top_z_m=float(table_hi[2]),non_robot_upward_load_N=float(max(0.,load)+outside),allow_other_object_support=True)
            return dict(location=loc,support=support,released=released,stable=stable)
        if support:self.last_supported[pair]=now
        elif (not support and loc is True and outside<.05 and released is True and stable is True
                and now-self.last_supported.get(pair,-np.inf)<=.08):
            ol,_=self.extent(self.ids(n),np.zeros(3),np.eye(3))
            _,sh=self.extent(gids,np.zeros(3),np.eye(3))
            gap=float(ol[2]-sh[2])
            self.detail["alternative_support_gap_m"]=gap
            support=True if abs(gap)<=.0005 else None if abs(gap)<=.002 else False
        return dict(location=loc,support=support,released=released,stable=stable)

    def ground(self,n):
        contacts=self.contacts[n]["load"]
        force=sum(v for g,v in contacts.items() if g in self.floor)
        self.detail[f"ground/{n}"]=float(force)
        return force>.05 and (n=="@robot" or self.d.xmat[self.body(n),8]>.85)

    def facts(self,candidate,t):
        tid=self.id; a=self.names;n=candidate or a[0]; self.detail={}; tag=None
        if tid in LIFT or tid in {"O07","O08"}:
            if tid in {"O07","O08"}:n=a[-1]
            r=self.contacts[n];threshold=max(.05,.1*self.weight(n)); sides=sorted(k for k,v in r["bearing"].items() if v>=threshold)
            self.detail["bearing"]=[dict(r["bearing"]),sum(r["load"].values())]
            control=bool(sides) and sum(r["load"].values())<threshold
            if tid=="H01":control=control and set(sides)=={"left","right"}
            if tid=="O07":control=control and len(sides)==1;tag=tuple(sides)
            if tid in LIFT:
                lo,_=self.extent(self.ids(n),np.zeros(3),np.eye(3))
                loc=None if n not in self.z0 else margin(float(lo[2]-self.z0[n]-(.03 if tid=="O02" else .04)))
            else:
                if tid=="O08":
                    body=a[0];entry=self.rule["bindings"]["goal_geometry_reference"]["drawer_cavity"]
                    lower,upper=np.array(entry["local_min"]),np.array(entry["local_max"])
                else:
                    body=self.m.body(int(self.m.body_parentid[self.body(a[0])])).name
                    b=self.body(body);origin,rot=self.d.xpos[b],self.d.xmat[b].reshape(3,3)
                    lower,_=self.extent([self.m.geom("office_c324").id],origin,rot)
                    _,upper=self.extent([self.m.geom("office_c327").id],origin,rot)
                b=self.body(body);lo,hi=self.extent(self.ids(n),self.d.xpos[b],self.d.xmat[b].reshape(3,3))
                loc=margin(float(max(np.max(lo-upper),np.max(lower-hi))))
            return dict(location=loc,control=control,stable=self.stable(n)),tag
        if tid=="H07":
            n=a[0];angle=abs(self.o._joint(n)-self.initial_joint[n]);self.detail["opening_rad"]=angle
            # Revolute hinge and actual door sweep in this compiled model determine the free aperture.
            opened=margin(angle-.65)
            if opened and any(g not in self.floor and int(self.m.geom_bodyid[g]) not in self.robot
                              for g in self.contacts[n]["touch"]):
                opened=None
            return dict(open=opened,stable=self.stable(n)),tag
        if tid=="O10":
            _,ev=self.o._ink();self.detail.update(ev)
            return dict(ink_removed=ev["remaining_ink_area_fraction"]<=.05*self.initial_ink),tag
        if tid=="R08":
            from humanoidbench.benchmark_extensions import barcode_alignment
            ok,ev=barcode_alignment(self.m,self.d,self.env.task["goals"]["barcode_scan"])
            self.detail.update(ev)
            if ok and ev["barcode_value"]=="HB-R11-20261121":self.events.setdefault("barcode_hit",t)
            return dict(barcode_hit="barcode_hit" in self.events),tag
        if tid=="O03":
            contact=bool(self.contacts[n]["touch"].intersection(self.ids(a[1])))
            force=float(np.linalg.norm(self.env.magnet.previous));self.detail["magnet_N"]=force
            return dict(location=contact,magnetic_attachment=contact and force>=.1,released=self.release(n),stable=self.stable(n,a[1])),tag
        if tid=="I06":
            distance = self._door_plane_minimum()
            wall = self._door_wall_penetration()
            pelvis=self.m.body(self.o.pelvis).name;self.detail["door_plane_min_m"]=distance
            return dict(inside_warehouse=all_of(margin(distance),not wall),stable=all_of(self.ground("@robot"),self.stable(pelvis))),tag
        if tid in {"O06","I08","I09","R10"}:
            cart=a[-1] if tid=="I09" else a[0]
            boxlo,boxhi=self.geo.bounds(cart)
            distance=float(np.linalg.norm((boxlo+boxhi)[:2]/2-self.goal));self.detail["goal_distance_m"]=distance
            if tid=="R10":
                if distance<=.3:self.events.setdefault("cart_arrived",t)
                one,two=(self.place(obj,a[-1]) for obj in a[1:3])
                return dict(cart_arrived="cart_arrived" in self.events,
                            **{"both_boxes_"+k:all_of(one[k],two[k]) for k in one}),tag
            facts=dict(location=margin((.5 if tid=="O06" else .2)-distance),ground_support=self.ground(cart),stable=self.stable(cart))
            if tid=="I09":
                basket=a[3];parts=[all_of(self.inside(p,basket),self.release(p),self.stable(p,basket)) for p in a[:3]]
                placed=self.place(basket,cart)
                facts.update(contents=all_of(*parts),upper_deck_support=all_of(placed["support"],placed["released"],placed["stable"]))
            return facts,tag
        if tid=="H04":
            if n not in self.initial_support:return dict(location=None,support=None,released=self.release(n),stable=self.stable(n),upright=None),tag
            dest=self.m.body(int(self.m.geom_bodyid[self.initial_support[n]])).name
            facts=self.place(n,dest);facts["upright"]=margin(float(self.d.xmat[self.body(n),8])-.92)
        elif tid=="H09":
            facts=self.place(a[1],a[2])
            facts["contents"]=all_of(self.inside(a[0],a[1]),self.stable(a[0],a[1]),self.release(a[0]))
        else:
            if tid=="H08":n,dest=a[1],a[2]
            elif tid=="R07":n,dest=a[1],a[2]
            else:dest=a[1]
            facts=self.place(n,dest,tid in INSIDE)
        if tid=="H10":
            pedal,lid=a[3],a[2]
            free=not any(self.contacts[z]["robot_points"] for z in (pedal,lid))
            facts["reset"]=all_of(abs(self.o._joint(pedal)-self.initial_joint[pedal])<=.04,
                                  abs(self.o._joint(lid)-self.initial_joint[lid])<=.12,free)
        if tid=="I10":
            # Slot axes and position are frozen at reset; this compiled slot is world-axis aligned only when its carton is.
            delta=(self.d.subtree_com[self.body(n)]-self.slot)@self.slot_axes
            facts["slot"]=margin(float(.08-max(abs(delta[:2]))))
        return facts,tag
