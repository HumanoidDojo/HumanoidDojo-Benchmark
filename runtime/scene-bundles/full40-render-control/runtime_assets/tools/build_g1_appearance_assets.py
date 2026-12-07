"""Author native SVG surface designs and rasterize copies for the renderers.

Build-time dependency: CairoSVG. Shipped PNGs need no runtime SVG dependency.
No original image is edited; source SVGs are the editable master assets.
"""
from pathlib import Path
import json
import math
import random
import cairosvg

ROOT = Path(__file__).parent
ASSETS = ROOT/'assets/scene_appearances'


def write(profile, name, body, width=512, height=512):
    folder = ASSETS/profile
    folder.mkdir(parents=True, exist_ok=True)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">{body}</svg>'
    (folder/f'{name}.svg').write_text(svg+'\n')
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(folder/f'{name}.png'))
    return f'assets/scene_appearances/{profile}/{name}.png'


def rect(color, w=512, h=512):
    return f'<rect width="{w}" height="{h}" fill="{color}"/>'


def text(x, y, words, size, color, **kw):
    return f'<text x="{x}" y="{y}" font-family="DejaVu Sans" font-size="{size}" font-weight="bold" fill="{color}" text-anchor="middle">{words}</text>'


def build():
    cfg = json.loads((ROOT/'configs/g1_scene_appearance_profiles.json').read_text())
    cfg['schema_version'] = 2
    cfg['description'] = ('Original is untouched. Midday (12:00) and evening (18:30) are illustrative time-of-day lighting presets, '
        'not geolocated solar simulations. Fixed exposure; primarily luminance contrast, near-neutral illuminants. '
        'New SVG-authored albedo designs and surface roughness, including furniture and product labels. Geometry, layout and physics unchanged.')
    cfg['aliases'] = {'cool_daylight': 'midday', 'warm_indoor': 'evening'}
    cfg['profiles'] = {'original': {'label': '原版基准／保留现有光照与材质', 'strict_noop': True,
                                   'time_of_day': 'existing authored baseline (unchanged)'}}
    cfg['scene_materials']['office'].update({'sage':'painted', 'Wilkhahn AT charcoal fabric':'fabric',
        'Wilkhahn AT graphite polymer':'accent', 'REV29_ivory':'painted', 'blue':'accent'})
    cfg['scene_materials']['retail'].update({'white':'painted', 'sage':'painted', 'orange':'accent',
        'Cereal_reference_print':'cereal', 'REV29_cola_red':'bottle_label', 'REV29_cola_PET':'bottle_pet'})
    cfg['scene_materials']['factory'].update({'blue':'painted', 'orange':'accent', 'green':'painted', 'kraft':'kraft'})
    cfg['scene_materials']['reference_apartment'].update({'reference_apartment_details_white':'painted'})
    for profile in ('midday', 'evening'):
        day = profile == 'midday'
        # Albedo is authored independently of light; no baked shadows/exposure compensation.
        wood_base, grain = ('#c6b48c','#91835f') if day else ('#70503d','#362a26')
        s = rect(wood_base)
        for x in range(-12,530,6):
            bend = 4+2*math.sin(x*.13)
            s += f'<path d="M{x},0 C{x+bend},128 {x-bend},384 {x},512" fill="none" stroke="{grain}" stroke-width="{.7+(x%4)*.25}" opacity=".6"/>'
        for x,y in [(112,180),(354,370)]:
            for r in range(3,19,3):
                s += f'<ellipse cx="{x}" cy="{y}" rx="{r}" ry="{r*4}" fill="none" stroke="{grain}" stroke-width=".7" opacity=".45"/>'
        wood = write(profile,'wood',s)
        base, thread = ('#697c78','#a5b7ab') if day else ('#b98564','#e0b99a')
        s=rect(base)
        for k in range(0,512,8):
            s+=f'<path d="M{k} 0V512 M0 {k}H512" stroke="{thread}" stroke-width="2" opacity=".55"/>'
        if not day:
            for k in range(0,512,128):
                s+=f'<rect x="{k}" width="24" height="512" fill="#744c3d" opacity=".38"/>'
        fabric=write(profile,'fabric',s)
        rng=random.Random(712)
        s=rect('#a8acaa' if day else '#c7bba6')
        chips=['#c3c8c4','#858d8c','#727b79'] if day else ['#faf0dc','#9e8c76','#af755c']
        for _ in range(480):
            x,y=rng.randrange(512),rng.randrange(512);r=rng.randrange(1,7)
            s+=f'<path d="M{x} {y}l{r} -{r} {r} {r+2} -{r+2} {r}Z" fill="{rng.choice(chips)}" opacity=".8"/>'
        tile=write(profile,'tile',s)
        colors={'wall':'#d8ddd6' if day else '#d9c8b6','painted':'#657e78' if day else '#b67d59',
                'accent':'#293f58' if day else '#eee0bc','bottle_pet':'#354f3f' if day else '#795336',
                'cap':'#235c68' if day else '#dfba65', 'concrete':'#959d9b' if day else '#aaa494',
                'stone':'#b4bfba' if day else '#d1baa0'}
        solids={k:write(profile,k,rect(v,32,32),32,32) for k,v in colors.items()}
        s=rect('#d1bd93' if day else '#ad8560')
        for k in range(0,512,4):
            s+=f'<path d="M0 {k}H512" stroke="#745d40" stroke-width=".5" opacity=".25"/>'
        kraft=write(profile,'kraft',s)
        # Flat folding-carton graphic, mapped separately to the existing box faces.
        ink,paper,accent=('#203b56','#f2e9cb','#79a18c') if day else ('#8e3f2a','#f5dfb2','#dc985a')
        s=rect(paper,512,768)+f'<rect width="512" height="182" fill="{ink}"/>'
        s+=text(256,75,'FIELD &amp; GRAIN',34,paper)+text(256,130,'WHOLE OAT CEREAL',22,paper)
        s+=f'<circle cx="256" cy="367" r="155" fill="{accent}"/>'
        for x in (167,256,345):
            s+=f'<path d="M{x} 485V260" stroke="{ink}" stroke-width="6"/>'
            for y in range(280,435,30):
                s+=f'<ellipse cx="{x-14}" cy="{y}" rx="10" ry="23" transform="rotate(-40 {x-14} {y})" fill="{paper}"/>'
                s+=f'<ellipse cx="{x+14}" cy="{y+12}" rx="10" ry="23" transform="rotate(40 {x+14} {y+12})" fill="{paper}"/>'
        s+=text(256,590,'ORIGINAL OATS' if day else 'HONEY CRUNCH',33,ink)
        s+=text(256,639,'WHOLE GRAINS  •  350 g',19,ink)
        s+=f'<path d="M32 682H480 M32 690H480" stroke="{ink}" stroke-width="3"/>'
        s+=text(256,735,'EVERYDAY PANTRY',19,ink)
        cereal=write(profile,'cereal',s,512,768)
        # A repeatable full wrap; the reserved last 32 px gives caps a plain finish.
        ink,paper,accent=('#194957','#e4eedc','#69a5a0') if day else ('#6e382d','#f7e5b4','#d6a85d')
        s=rect(ink,1024,512)
        for x in range(0,1024,256):
            s+=f'<path d="M{x} 0l100 480h55L{x+55} 0Z" fill="{accent}" opacity=".4"/>'
        s+=f'<path d="M0 35H1024 M0 435H1024" stroke="{paper}" stroke-width="12"/>'
        for x in (256,768):
            s+=text(x,245,'COLA',104,paper)+text(x,309,'BOTANICAL' if day else 'CLASSIC GOLD',25,paper)
            s+=text(x,383,'SPARKLING  •  330 ml',19,paper)
        s+=f'<rect y="480" width="1024" height="32" fill="{colors["cap"]}"/>'
        bottle=write(profile,'bottle_label',s,1024,512)
        def surface(file,roughness,uv=None):
            row={'texture_file':file,'roughness':roughness}
            if uv:row['uv_mode']=uv
            return row
        surfaces={k:surface(solids[k], .78 if k=='wall' else .5) for k in ('wall','painted','accent','concrete','stone','bottle_pet')}
        surfaces.update(wood=surface(wood,.62 if day else .32,'box_faces'),wood_floor=surface(wood,.48 if day else .38,'box_faces'),
            fabric=surface(fabric,.91,'box_faces'),tile=surface(tile,.65 if day else .42,'box_faces'),
            kraft=surface(kraft,.88,'box_faces'),cereal=surface(cereal,.68,'box_faces'),
            bottle_label=surface(solids['cap'],.38))
        surfaces['bottle_label'].update(label_texture_file=bottle,uv_mode='bottle_label')
        surfaces['bottle_pet']['roughness']=.22 if day else .3
        light_scales={'daylight':1.9,'sun':1.6,'ceiling':.65,'environment':1.35} if day else {'daylight':.035,'sun':.015,'ceiling':.48,'environment':.08}
        cfg['profiles'][profile]={'label':'正午 12:00／明亮日光／浅木与绿色涂装' if day else '傍晚 18:30／弱天光与室内灯／胡桃木与陶土涂装',
            'time_of_day':'12:00' if day else '18:30','time_model':'illustrative preset; fixed authored light directions',
            'mujoco_lighting':{'intensity_scale':1.35 if day else .34,'ambient_scale':1.1 if day else .16,
                               'headlight_scale':1.05 if day else .22,'color':[1,1,1] if day else [1,.98,.95]},
            'lights':{k:{'intensity_scale':v,'color':[1,1,1] if day else [1,.98,.95]} for k,v in light_scales.items()},
            'surfaces':surfaces}
        if not day:
            # The apartment has no authored ceiling lights. Retain more indirect
            # fill so the evening setup remains usable without moving/adding lamps.
            cfg['profiles'][profile]['scene_overrides']={'reference_apartment':{
                'mujoco_lighting':{'intensity_scale':.7,'ambient_scale':.55,'headlight_scale':.65,'color':[1,.98,.95]},
                'lights':{k:{'intensity_scale':v,'color':[1,.98,.95]} for k,v in
                          {'daylight':.12,'sun':.04,'ceiling':.48,'environment':.25}.items()}}}
    (ROOT/'configs/g1_scene_appearance_profiles.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    build()
