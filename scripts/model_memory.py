"""Forge Model Save Preset 1.0.1 — no dependencies or core file changes."""
import ast
import functools
import inspect
import textwrap
import json
import logging
import os
import tempfile
import threading
from pathlib import Path

import gradio as gr
from modules import scripts, script_callbacks, shared, sd_models
from modules_forge import main_entry

LOG = logging.getLogger('Forge Model Save Preset')
PREFIX = 'model_memory_'
LOCK = threading.RLock()
# key: (label, default enabled, processing attribute, infotext field)
FIELDS = {
    'sampler': ('Sampler', True, 'sampler_name', 'sampler_name'),
    'scheduler': ('Scheduler', True, 'scheduler', 'scheduler'),
    'steps': ('Sampling steps', True, 'steps', 'Steps'),
    'cfg': ('CFG scale', True, 'cfg_scale', 'CFG scale'),
    'distilled_cfg': ('Shift / Distilled CFG (same Forge control)', True, 'distilled_cfg_scale', 'Distilled CFG Scale'),
    'width': ('Width', False, 'width', 'Size-1'),
    'height': ('Height', False, 'height', 'Size-2'),
    'denoise': ('Denoising strength (img2img)', True, 'denoising_strength', 'Denoising strength'),
    'batch_size': ('Batch size / frames', False, 'batch_size', 'Batch size'),
    'batch_count': ('Batch count', False, 'n_iter', None),
    'seed': ('Seed', False, 'seed', 'Seed'),
    'prompt': ('Prompt', False, 'prompt', 'Prompt'),
    'negative_prompt': ('Negative prompt', False, 'negative_prompt', 'Negative prompt'),
    'modules': ('VAE / Text Encoder (combined selector)', True, None, None),
    'dtype': ('Diffusion in Low Bits', False, None, None),
    'hr_steps': ('Hires steps (txt2img)', False, 'hr_second_pass_steps', 'Hires steps'),
    'hr_cfg': ('Hires CFG (txt2img)', False, 'hr_cfg', 'Hires CFG Scale'),
    'hr_distilled_cfg': ('Hires Shift / Distilled CFG (txt2img)', False, 'hr_distilled_cfg', 'Hires Distilled CFG Scale'),
    'hr_denoise': ('Hires denoising strength (txt2img)', False, 'denoising_strength', 'Denoising strength'),
    'hr_scale': ('Hires upscale factor (txt2img)', False, 'hr_scale', 'Hires upscale'),
    'hr_upscaler': ('Hires upscaler (txt2img)', False, 'hr_upscaler', 'Hires upscaler'),
}
MODES = ('txt2img', 'img2img')
COMPONENTS = {}

def option(key, default=True):
    return getattr(shared.opts, PREFIX + key, default)

def enabled(key):
    return bool(option(key, FIELDS[key][1]))

def settings():
    from modules.options import OptionInfo, options_section
    section = ('model_memory', 'Model Save Preset', 'generation')
    options = {
        PREFIX+'enabled': OptionInfo(True, 'Enable Model Save Preset'),
        PREFIX+'restore': OptionInfo(True, 'Restore settings when selecting a checkpoint'),
        PREFIX+'save': OptionInfo(True, 'Save settings after a successful generation'),
    }
    options.update({PREFIX+k: OptionInfo(v[1], 'Remember: '+v[0]) for k,v in FIELDS.items()})
    for key, info in options_section(section, options).items():
        shared.opts.add_option(key, info)

script_callbacks.on_ui_settings(settings)

def checkpoint_info(name):
    # Exact aliases only. Never fall back to another checkpoint or substring match.
    if not isinstance(name, str) or not name:
        return None
    info = sd_models.checkpoint_aliases.get(name)
    if info is not None:
        return info
    for candidate in list(sd_models.checkpoints_list.values()):
        if name in (getattr(candidate, 'name', None), getattr(candidate, 'short_title', None), getattr(candidate, 'title', None)):
            return candidate
    return None

def model_path(info):
    return Path(os.path.realpath(info.filename))

def sidecar(info):
    path = model_path(info)
    return path.with_name(path.name + '.settings.json')

def read(info):
    path = sidecar(info)
    try:
        if not path.is_file():
            return {}
        if path.stat().st_size > 2_000_000:
            raise ValueError('settings file exceeds 2 MB')
        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get('version') != 1 or data.get('model') != model_path(info).name:
            raise ValueError('unrecognized settings format or checkpoint name')
        return data
    except (OSError, ValueError, TypeError) as exc:
        LOG.warning('Cannot read %s: %s', path, exc)
        return {}

def write(info, mode, values, common):
    path = sidecar(info)
    with LOCK:
        data = read(info)
        # Do not silently overwrite a corrupt or unrecognized file.
        if path.exists() and not data:
            LOG.warning('Existing settings file left unchanged: %s', path)
            return
        previous = json.dumps(data, sort_keys=True, ensure_ascii=False)
        data.update(version=1, model=model_path(info).name)
        for section, update in ((mode, values), ('common', common)):
            old = data.get(section, {})
            if not isinstance(old, dict):
                LOG.warning('Invalid section %s in %s', section, path)
                return
            data[section] = {**old, **update}
        if json.dumps(data, sort_keys=True, ensure_ascii=False) == previous:
            return
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, prefix='.'+path.name+'.', suffix='.tmp', delete=False) as f:
                tmp = f.name
                json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.write('\n')
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)

def section(data, mode):
    value = data.get(mode, {})
    return value if isinstance(value, dict) else {}

def choices(component):
    return [c[1] if isinstance(c, (tuple,list)) and len(c)==2 else c for c in (getattr(component, 'choices', None) or [])]

def valid(component, value):
    # Never submit obsolete dropdown values or invalid slider ranges to Gradio.
    if isinstance(value, bool) or value is None:
        return False
    opts = choices(component)
    if opts and value not in opts:
        return False
    lo, hi = getattr(component,'minimum',None), getattr(component,'maximum',None)
    if lo is not None and hi is not None:
        return isinstance(value,(int,float)) and lo <= value <= hi
    return isinstance(value,(str,int,float))

def module_values(stored):
    if not isinstance(stored,list) or not all(isinstance(v,str) for v in stored):
        return None
    # The Neo registry keys are basenames; use the current registry for display aliases.
    names = [os.path.basename(v.replace('\\','/')) for v in stored]
    if not all(n in main_entry.module_list for n in names):
        LOG.warning('Some saved VAE/TE files are missing; leaving current selection unchanged')
        return None
    if getattr(shared.opts,'sd_modules_dropdown_use_short',True):
        return names
    if not all(n in main_entry.module_map for n in names):
        return None
    return [main_entry.module_map[n] for n in names]

def restore_data(name):
    if not option('enabled') or not option('restore'):
        return {}
    info = checkpoint_info(name)
    return read(info) if info else {}

def restored_common(data):
    common = section(data,'common')
    result = {}
    if enabled('modules') and 'modules' in common:
        values = module_values(common['modules'])
        if values is not None:
            result['modules'] = values
    if enabled('dtype') and isinstance(common.get('dtype'), str) and common['dtype'] in main_entry.forge_unet_storage_dtype_options:
        result['dtype'] = common['dtype']
    return result

def apply_common(name, preset, common):
    if not common:
        return
    # Synchronize native backend options, not just visible dropdowns.
    if not checkpoint_info(name):
        return
    main_entry.checkpoint_change(name, preset, save=False, refresh=False)
    if 'modules' in common:
        main_entry.modules_change(common['modules'], preset, save=False, refresh=False)
    if 'dtype' in common:
        main_entry.dtype_change(common['dtype'], preset, save=False, refresh=False)
    shared.opts.save(shared.config_filename)
    main_entry.refresh_model_loading_parameters()

def capture_components():
    from modules import infotext_utils
    COMPONENTS.clear()
    for mode in MODES:
        fields = infotext_utils.paste_fields.get(mode, {}).get('fields', [])
        by_id = {getattr(getattr(f,'component',None),'elem_id',None): getattr(f,'component',None) for f in fields}
        for key, (_,_,_,label) in FIELDS.items():
            if key in ('modules','dtype') or (mode=='txt2img' and key=='denoise') or (mode=='img2img' and key.startswith('hr_')):
                continue
            comp = None
            if key=='batch_count':
                comp = by_id.get(mode+'_batch_count')
            elif label:
                comp = main_entry.get_a1111_ui_component(mode,label)
            if comp is not None:
                COMPONENTS[(mode,key)] = comp
    # Components not in the infotext registry are discovered by callback.
    for mode in MODES:
        for key, suffix in [('batch_count','batch_count'),('batch_size','batch_size'),('denoise','denoising_strength'),('hr_denoise','denoising_strength'),('prompt','prompt'),('negative_prompt','neg_prompt')]:
            if (mode=='txt2img' and key=='denoise') or (mode=='img2img' and key.startswith('hr_')):
                continue
            comp = CAPTURED.get(mode+'_'+suffix)
            if comp is not None:
                COMPONENTS[(mode,key)] = comp

CAPTURED = {}
def after_component(component, **kwargs):
    eid = getattr(component,'elem_id',None) or kwargs.get('elem_id')
    if eid and eid.startswith(('txt2img_','img2img_')):
        CAPTURED[eid] = component
script_callbacks.on_after_component(after_component)

# Resolve the positional preset outputs from the installed Forge revision.
# Unknown controls (e.g. Hires sampler/scheduler/resize) retain native values.
PRESET_TARGETS = {
    'ui_vae': ('common', 'modules'),
    'ui_forge_unet_dtype': ('common', 'dtype'),
    'ui_txt2img_steps': ('txt2img', 'steps'),
    'ui_txt2img_hr_steps': ('txt2img', 'hr_steps'),
    'ui_img2img_steps': ('img2img', 'steps'),
    'ui_txt2img_sampler': ('txt2img', 'sampler'),
    'ui_img2img_sampler': ('img2img', 'sampler'),
    'ui_txt2img_scheduler': ('txt2img', 'scheduler'),
    'ui_img2img_scheduler': ('img2img', 'scheduler'),
    'ui_txt2img_width': ('txt2img', 'width'),
    'ui_img2img_width': ('img2img', 'width'),
    'ui_txt2img_height': ('txt2img', 'height'),
    'ui_img2img_height': ('img2img', 'height'),
    'ui_txt2img_cfg': ('txt2img', 'cfg'),
    'ui_txt2img_hr_cfg': ('txt2img', 'hr_cfg'),
    'ui_img2img_cfg': ('img2img', 'cfg'),
    'ui_txt2img_distilled_cfg': ('txt2img', 'distilled_cfg'),
    'ui_txt2img_hr_distilled_cfg': ('txt2img', 'hr_distilled_cfg'),
    'ui_img2img_distilled_cfg': ('img2img', 'distilled_cfg'),
    'ui_txt2img_batch_size': ('txt2img', 'batch_size'),
    'ui_img2img_batch_size': ('img2img', 'batch_size'),
}

def preset_layout_from_source(source):
    tree = ast.parse(textwrap.dedent(source))
    assignments = [
        n.value for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'output_targets' for t in n.targets)
    ]
    if len(assignments) != 1 or not isinstance(assignments[0], (ast.List, ast.Tuple)):
        return None
    elements = assignments[0].elts
    if not all(isinstance(n, ast.Name) for n in elements):
        return None
    names = [n.id for n in elements]
    if names.count('ui_checkpoint') != 1 or len(set(names)) != len(names):
        return None
    if not {'ui_vae', 'ui_forge_unet_dtype', 'ui_txt2img_steps', 'ui_img2img_steps'}.issubset(names):
        return None
    # Confirm that this list is actually registered with the native preset callback.
    if not any(
        isinstance(n, ast.Call)
        and (any(isinstance(arg, ast.Name) and arg.id == 'on_preset_change' for arg in n.args)
             or any(k.arg == 'fn' and isinstance(k.value, ast.Name)
                    and k.value.id == 'on_preset_change' for k in n.keywords))
        and any(k.arg == 'outputs' and isinstance(k.value, ast.Name)
                and k.value.id == 'output_targets' for k in n.keywords)
        for n in ast.walk(tree)
    ):
        return None
    return names.index('ui_checkpoint'), tuple(PRESET_TARGETS.get(name) for name in names)

def discover_preset_layout(main):
    try:
        return preset_layout_from_source(inspect.getsource(inspect.unwrap(main)))
    except (OSError, TypeError, SyntaxError):
        return None

def valid_preset_value(component, value, native_update):
    # The new preset may change slider limits (e.g. video frame count) or choices.
    # Validate against the incoming metadata, not the previously selected preset.
    if isinstance(value, bool) or value is None:
        return False
    if not isinstance(value, (str, int, float)):
        return False
    options = native_update.get('choices', getattr(component, 'choices', None))
    options = [c[1] if isinstance(c, (tuple,list)) and len(c)==2 else c for c in (options or [])]
    if options and value not in options:
        return False
    lo = native_update.get('minimum', getattr(component, 'minimum', None))
    hi = native_update.get('maximum', getattr(component, 'maximum', None))
    if lo is not None and hi is not None:
        return isinstance(value, (int,float)) and lo <= value <= hi
    return True

def patch_preset(original, layout=None):
    @functools.wraps(original)
    def wrapped(preset):
        # Let Forge choose the target checkpoint and native preset values first.
        out = original(preset)
        try:
            if layout is None:
                return out
            checkpoint_index, fields = layout
            if not isinstance(out, (list, tuple)) or len(out) != len(fields) or not isinstance(out[checkpoint_index],dict):
                return out
            name = out[checkpoint_index].get('value')
            data = restore_data(name)
            if not data:
                return out
            common = restored_common(data)
            result = list(out)
            for i, pair in enumerate(fields):
                if pair is None or not isinstance(out[i],dict):
                    continue
                mode,key = pair
                if mode=='common':
                    if key not in common: continue
                    value = common[key]
                else:
                    values = section(data,mode)
                    comp = COMPONENTS.get(pair)
                    if not enabled(key) or key not in values or comp is None or not valid_preset_value(comp,values[key],out[i]): continue
                    value = values[key]
                result[i] = {**out[i],'value':value}
            # The native success chain receives the final checkpoint/modules/dtype.
            # On startup the selected model may already be active.
            current = checkpoint_info(getattr(shared.opts,'sd_model_checkpoint',None))
            if common and current is not None and current is checkpoint_info(name):
                apply_common(name,preset,common)
            return tuple(result) if isinstance(out, tuple) else result
        except Exception:
            LOG.exception('Preset restore failed; using native settings')
            return out
    return wrapped

def wire_ui():
    capture_components()
    pairs = list(COMPONENTS)
    outputs = [COMPONENTS[p] for p in pairs] + [main_entry.ui_vae, main_entry.ui_forge_unet_dtype]
    # Avoid duplicate output components if a Forge revision uses shared controls.
    if len({id(c) for c in outputs}) != len(outputs):
        LOG.warning('Duplicate UI controls; manual restoration disabled')
        return
    def restore(name,preset):
        try:
            data = restore_data(name)
            if not data:
                return [gr.skip() for _ in outputs]
            result = []
            for pair in pairs:
                mode,key = pair
                values = section(data,mode)
                value = values.get(key)
                result.append(gr.update(value=value) if enabled(key) and key in values and valid(COMPONENTS[pair],value) else gr.skip())
            common = restored_common(data)
            apply_common(name,preset,common)
            result.extend(gr.update(value=common[k]) if k in common else gr.skip() for k in ('modules','dtype'))
            return result
        except Exception:
            LOG.exception('Checkpoint restore failed')
            return [gr.skip() for _ in outputs]
    # .input fires only on user selection; native preset updates are handled above.
    main_entry.ui_checkpoint.input(fn=restore, inputs=[main_entry.ui_checkpoint,main_entry.ui_forge_preset], outputs=outputs, queue=False, show_progress=False)
    LOG.info('v1.0.1: connected %d generation controls',len(pairs))

# Install only during UI construction so Gradio includes events in its graph.
# Runtime wrapper only; no core source files are modified.
ORIGINAL_MAIN = getattr(main_entry.forge_main_entry,'_model_memory_original',main_entry.forge_main_entry)
ORIGINAL_PRESET = getattr(main_entry.on_preset_change,'_model_memory_original',main_entry.on_preset_change)
@functools.wraps(ORIGINAL_MAIN)
def main_wrapper(*args,**kwargs):
    try:
        capture_components()
    except Exception:
        LOG.exception('Cannot capture UI controls before native startup')
    result = ORIGINAL_MAIN(*args,**kwargs)
    try:
        wire_ui()
    except Exception:
        LOG.exception('UI setup failed; native Forge remains available')
    return result
main_wrapper._model_memory_original = ORIGINAL_MAIN
PRESET_LAYOUT = discover_preset_layout(ORIGINAL_MAIN)
if PRESET_LAYOUT is None:
    LOG.warning('Unrecognized Forge preset outputs; checkpoint restoration remains available')
preset_wrapper = patch_preset(ORIGINAL_PRESET, PRESET_LAYOUT)
preset_wrapper._model_memory_original = ORIGINAL_PRESET
main_entry.forge_main_entry = main_wrapper
main_entry.on_preset_change = preset_wrapper

def unload():
    if main_entry.forge_main_entry is main_wrapper:
        main_entry.forge_main_entry = ORIGINAL_MAIN
    if main_entry.on_preset_change is preset_wrapper:
        main_entry.on_preset_change = ORIGINAL_PRESET
    CAPTURED.clear()
    COMPONENTS.clear()
script_callbacks.on_script_unloaded(unload)

class Script(scripts.Script):
    def title(self):
        return 'Forge Model Save Preset'
    def show(self,is_img2img):
        return scripts.AlwaysVisible
    def ui(self,is_img2img):
        return []
    def before_process(self,p,*args):
        p._model_memory_snapshot = None
        if not option('enabled') or not option('save'):
            return
        # Avoid temporary override, XYZ plot, API and internal detail passes.
        if getattr(p,'override_settings',None) or getattr(p,'is_xyz_pass',False) or getattr(p,'is_api',False) or getattr(p,'txt2img_upscale',False) or getattr(p,'do_not_save_samples',False):
            return
        try:
            info = checkpoint_info(getattr(shared.opts,'sd_model_checkpoint',None))
            if info is None:
                return
            mode = 'img2img' if self.is_img2img else 'txt2img'
            values = {}
            for key,(_,_,attr,_) in FIELDS.items():
                if not enabled(key) or not attr or (mode=='txt2img' and key=='denoise') or (mode=='img2img' and key.startswith('hr_')):
                    continue
                if key.startswith('hr_') and not getattr(p,'enable_hr',False):
                    continue
                value = getattr(p,attr,None)
                if isinstance(value,(str,int,float)) and not isinstance(value,bool):
                    values[key] = value
            common = {}
            if enabled('modules'):
                common['modules'] = [os.path.basename(str(v).replace('\\','/')) for v in getattr(shared.opts,'forge_additional_modules',[])]
            if enabled('dtype'):
                common['dtype'] = getattr(shared.opts,'forge_unet_storage_dtype','Automatic')
            p._model_memory_snapshot = (info,mode,values,common)
        except Exception:
            LOG.exception('Cannot capture generation settings')
    def postprocess(self,p,processed,*args):
        snapshot = getattr(p,'_model_memory_snapshot',None)
        p._model_memory_snapshot = None
        if not snapshot or not option('enabled') or not option('save'):
            return
        try:
            state = shared.state
            if getattr(state,'interrupted',False) or getattr(state,'skipped',False) or getattr(state,'stopping_generation',False):
                return
            if not getattr(processed,'images',None):
                return
            info,mode,values,common = snapshot
            actual = getattr(getattr(p,'sd_model',None),'sd_checkpoint_info',None)
            if actual is None or model_path(actual)!=model_path(info):
                return
            # Respect a changed global checkbox even if generation began earlier.
            values = {k:v for k,v in values.items() if enabled(k)}
            common = {k:v for k,v in common.items() if enabled(k)}
            if values or common:
                write(info,mode,values,common)
        except Exception:
            LOG.exception('Cannot save generation settings; image generation unaffected')
