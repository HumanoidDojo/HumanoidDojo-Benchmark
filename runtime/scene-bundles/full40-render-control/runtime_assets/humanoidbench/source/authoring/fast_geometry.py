# Direct data construction keeps repeated retail stock efficient and shares geometry.
CACHE={}
def primitive(name,verts,faces,loc,mat,bevel=0,smooth=False,uv=None,key=None,rot=None):
    if key not in CACHE:
        me=bpy.data.meshes.new(name+'_mesh');me.from_pydata(verts,[],faces);me.update()
        if uv:
            layer=me.uv_layers.new()
            for poly in me.polygons:
                for j,li in enumerate(poly.loop_indices):layer.data[li].uv=uv(poly,me.loops[li].vertex_index,j)
        if mat:me.materials.append(M[mat])
        for p in me.polygons:p.use_smooth=smooth and len(p.vertices)==4
        CACHE[key]=me
    ob=bpy.data.objects.new(name,CACHE[key]);scene.collection.objects.link(ob);ob.location=loc
    if GROUP:ob.parent=GROUP
    if rot:ob.rotation_euler=rot
    if bevel:
        b=ob.modifiers.new('Edge radii','BEVEL');b.width=bevel;b.segments=3
        n=ob.modifiers.new('Weighted normals','WEIGHTED_NORMAL');n.keep_sharp=True
    return ob
def cube(name,size,loc,mat='white',bevel=.006,rot=None):
    x,y,z=[a/2 for a in size];vs=[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)];fs=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    uv=lambda p,v,j: [(0,0),(1,0),(1,1),(0,1)][j]
    return primitive(name,vs,fs,loc,mat,min(bevel,min(size)*.24),False,uv,('cube',tuple(size),mat),rot)
def cyl(name,r,h,loc,mat='steel',axis='z',bevel=.002,verts=32):
    vs=[(r*math.cos(i*2*math.pi/verts),r*math.sin(i*2*math.pi/verts),z) for z in [-h/2,h/2] for i in range(verts)]
    fs=[(i,(i+1)%verts,(i+1)%verts+verts,i+verts) for i in range(verts)]+[tuple(reversed(range(verts))),tuple(range(verts,2*verts))]
    def uv(p,v,j):
        if len(p.vertices)>4:return (vs[v][0]/r/2+.5,vs[v][1]/r/2+.5)
        i=p.index;return [(i/verts,0),((i+1)/verts,0),((i+1)/verts,1),(i/verts,1)][j]
    rot=(0,math.pi/2,0) if axis=='x' else (math.pi/2,0,0) if axis=='y' else None
    return primitive(name,vs,fs,loc,mat,min(bevel,r*.3,h*.2),True,uv,('cyl',r,h,verts,mat),rot)
def torus(name,major,minor,loc,mat='dark',rot=(0,0,0)):
    n,m=40,8;vs=[];fs=[]
    for i in range(n):
        a=i*2*math.pi/n
        for j in range(m):
            b=j*2*math.pi/m;vs.append(((major+minor*math.cos(b))*math.cos(a),(major+minor*math.cos(b))*math.sin(a),minor*math.sin(b)))
    for i in range(n):
        for j in range(m):fs.append((i*m+j,((i+1)%n)*m+j,((i+1)%n)*m+(j+1)%m,i*m+(j+1)%m))
    return primitive(name,vs,fs,loc,mat,0,True,None,('torus',major,minor,mat),rot)
def sphere(name,loc,scale,mat):
    n,m=20,10;vs=[];fs=[]
    for j in range(m+1):
        b=j*math.pi/m
        for i in range(n):
            a=i*2*math.pi/n;vs.append((scale[0]*math.sin(b)*math.cos(a),scale[1]*math.sin(b)*math.sin(a),scale[2]*math.cos(b)))
    for j in range(m):
        for i in range(n):fs.append((j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i))
    return primitive(name,vs,fs,loc,mat,0,True,None,('sphere',tuple(scale),mat))
def decal(name,w,h,loc,mat,rot=(math.pi/2,0,0)):
    vs=[(-w/2,-h/2,0),(w/2,-h/2,0),(w/2,h/2,0),(-w/2,h/2,0)];uv=lambda p,v,j:[(0,0),(1,0),(1,1),(0,1)][j]
    return primitive(name,vs,[(0,1,2,3)],loc,mat,0,False,uv,('decal',w,h,mat),rot)
