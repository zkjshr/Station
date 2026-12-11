import json, os
import Rhino

DOC = __rhino_doc__
OUT = r"D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/hongqiao_all.obj"
MANIFEST = r"D:/GodotProject/WordModel/stages/rhino/hongqiao_glb/obj_manifest.json"
lay_colors = {}
for i in range(DOC.Layers.Count):
    lay = DOC.Layers[i]
    try:
        c = lay.Color
        lay_colors[lay.Name] = (round(c.R/255, 3), round(c.G/255, 3), round(c.B/255, 3))
    except Exception:
        pass

def to_mesh(g):
    t = g.GetType().Name
    if t == "Mesh":
        m = g
        m.Faces.ConvertQuadsToTriangles()
        m.Normals.ComputeNormals()
        return m
    try:
        brep = g.ToBrep()
        if brep is None:
            return None
        ms = Rhino.Geometry.Mesh.CreateFromBrep(brep, Rhino.Geometry.MeshingParameters.Coarse)
        if not ms or ms.Length == 0:
            return None
        m = ms[0]
        for k in range(1, ms.Length):
            m.Append(ms[k])
        m.Faces.ConvertQuadsToTriangles()
        m.Normals.ComputeNormals()
        return m
    except Exception:
        return None

def box_mesh(bb):
    m = Rhino.Geometry.Mesh()
    x0, x1 = bb.Min.X, bb.Max.X
    y0, y1 = bb.Min.Y, bb.Max.Y
    z0, z1 = bb.Min.Z, bb.Max.Z
    P = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
         (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
    for q in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(2,3,7,6),(1,2,6,5),(3,0,4,7)]:
        m.Vertices.Add(*P[q[0]]); m.Vertices.Add(*P[q[1]])
        m.Vertices.Add(*P[q[2]]); m.Vertices.Add(*P[q[3]])
        i = m.Faces.Count
        m.Faces.AddFace(i, i+1, i+2, i+3)
    m.Normals.ComputeNormals()
    return m

lines = ["# Hongqiao 3dm via rhino-mcp; units: meters; y-up: (x, z, -y) from Rhino mm"]
manifest = []
global_base = 1   # OBJ 顶点 1 起始
n = 0
for o in DOC.Objects:
    g = o.Geometry
    layer = DOC.Layers[o.Attributes.LayerIndex].Name
    m = to_mesh(g)
    if m is None:
        m = box_mesh(g.GetBoundingBox(True))
    name = (o.Attributes.Name or "%s_%d" % (layer, n)).replace("/", "_").replace(" ", "_")
    lines.append("o hq_%03d" % n)
    vcount = 0
    for i in range(m.Vertices.Count):
        v = m.Vertices[i]
        # mm -> m,z-up -> y-up(右手旋转,无镜像)
        lines.append("v %.6f %.6f %.6f" % (v.X/1000.0, v.Z/1000.0, -v.Y/1000.0))
        vcount += 1
    for i in range(m.Faces.Count):
        f = m.Faces.GetFace(i)
        a = global_base + f.A
        b = global_base + f.B
        c = global_base + f.C
        if f.IsQuad:
            d = global_base + f.D
            lines.append("f %d %d %d %d" % (a, b, c, d))
        else:
            lines.append("f %d %d %d" % (a, b, c))
    global_base += vcount
    manifest.append({"obj": "hq_%03d" % n, "file": "hq_%03d.glb" % n,
                     "layer": layer, "object": name,
                     "color": list(lay_colors.get(layer, (0.6, 0.6, 0.6)))})
    n += 1

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
json.dump({"objects": manifest}, open(MANIFEST, "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("OBJ_OBJECTS", n, "| file size MB", round(os.path.getsize(OUT)/1048576, 1))
