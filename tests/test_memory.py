import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

N=types.SimpleNamespace
opts=N(sd_model_checkpoint='model',forge_additional_modules=[],forge_unet_storage_dtype='Automatic')
shared=N(opts=opts,state=N(interrupted=False,skipped=False),config_filename='config.json')
sd=N(checkpoint_aliases={},checkpoints_list={})
callbacks=N(**{k:lambda f:None for k in ['on_ui_settings','on_after_component','on_script_unloaded']})
main=N(forge_main_entry=lambda:None,on_preset_change=lambda p:[],module_list={'vae.safetensors':'/x/vae.safetensors'},module_map={'vae.safetensors':'vae.safetensors'},forge_unet_storage_dtype_options={'Automatic':None})
modules=N(scripts=N(Script=object,AlwaysVisible=True),script_callbacks=callbacks,shared=shared,sd_models=sd)
with patch.dict(sys.modules,{'modules':modules,'modules_forge':N(main_entry=main),'gradio':N()}):
    spec=importlib.util.spec_from_file_location('memory',pathlib.Path(__file__).parents[1]/'scripts/model_memory.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=pathlib.Path(self.tmp.name)/'model.safetensors';self.path.touch()
        self.info=N(filename=str(self.path));sd.checkpoint_aliases={'model':self.info}
    def test_merge_and_noop(self):
        m.write(self.info,'txt2img',{'steps':20},{'modules':['vae.safetensors']})
        m.write(self.info,'img2img',{'denoise':.5},{})
        m.write(self.info,'txt2img',{'cfg':4},{})
        d=m.read(self.info);self.assertEqual(d['txt2img'],{'steps':20,'cfg':4});self.assertEqual(d['img2img'],{'denoise':.5});self.assertEqual(d['common']['modules'],['vae.safetensors'])
        t=m.sidecar(self.info).stat().st_mtime_ns;m.write(self.info,'txt2img',{'cfg':4},{})
        self.assertEqual(t,m.sidecar(self.info).stat().st_mtime_ns)
    def test_corrupt(self):
        p=m.sidecar(self.info);p.write_text('broken');m.write(self.info,'txt2img',{'steps':8},{})
        self.assertEqual(p.read_text(),'broken')
    def test_exact(self):
        self.assertIsNone(m.checkpoint_info('mode'));self.assertIs(m.checkpoint_info('model'),self.info)
    def test_module_validation(self):
        self.assertEqual(m.module_values(['vae.safetensors']),['vae.safetensors']);self.assertIsNone(m.module_values(['missing']));self.assertEqual(m.module_values([]),[])
    def test_valid(self):
        self.assertFalse(m.valid(N(minimum=1,maximum=30),31));self.assertTrue(m.valid(N(minimum=1,maximum=30),20));self.assertFalse(m.valid(N(choices=[('Euler','Euler')]),'bad'))
    def test_generation(self):
        s=m.Script();s.is_img2img=False
        p=N(steps=20,cfg_scale=4,sd_model=N(sd_checkpoint_info=self.info));s.before_process(p);s.postprocess(p,N(images=[object()]));self.assertEqual(m.read(self.info)['txt2img']['steps'],20)
        p.steps=8;s.before_process(p);shared.state.interrupted=True
        try:s.postprocess(p,N(images=[object()]))
        finally:shared.state.interrupted=False
        self.assertEqual(m.read(self.info)['txt2img']['steps'],20)
    def test_preset(self):
        m.write(self.info,'txt2img',{'steps':8},{})
        m.COMPONENTS[('txt2img','steps')]=N(minimum=1,maximum=150)
        out=[{'value':'model'}]+[{'value':20,'__type__':'update'} for _ in range(21)]
        self.assertEqual(m.patch_preset(lambda p:out, (0, (None, None, None, ('txt2img','steps')) + (None,)*18))('x')[3]['value'],8)
        self.assertEqual(out[3]['value'],20)
    def test_native_layout_and_new_preset(self):
        names = ['ui_checkpoint', 'ui_vae', 'ui_forge_unet_dtype',
                 'ui_txt2img_steps', 'ui_txt2img_hr_steps', 'ui_img2img_steps',
                 'ui_txt2img_sampler', 'ui_txt2img_hr_sampler', 'ui_img2img_sampler',
                 'ui_txt2img_scheduler', 'ui_txt2img_hr_scheduler', 'ui_img2img_scheduler',
                 'ui_txt2img_width', 'ui_txt2img_hr_resize_x', 'ui_img2img_width',
                 'ui_txt2img_height', 'ui_txt2img_hr_resize_y', 'ui_img2img_height',
                 'ui_txt2img_cfg', 'ui_txt2img_hr_cfg', 'ui_img2img_cfg',
                 'ui_txt2img_distilled_cfg', 'ui_txt2img_hr_distilled_cfg', 'ui_img2img_distilled_cfg',
                 'ui_txt2img_batch_size', 'ui_img2img_batch_size']
        source = 'def f():\n    output_targets = [' + ','.join(names) + ']\n    ui_forge_preset.change(on_preset_change, outputs=output_targets)'
        layout = m.preset_layout_from_source(source)
        self.assertEqual(len(layout[1]),26)
        self.assertIsNone(layout[1][7])
        self.assertEqual(layout[1][18],('txt2img','cfg'))
        self.assertIsNone(m.preset_layout_from_source(source.replace('outputs=output_targets','outputs=[]')))
        m.write(self.info,'txt2img',{'steps':9,'cfg':3,'batch_size':41},{})
        m.write(self.info,'img2img',{'steps':12},{})
        for key in ('steps','cfg','batch_size'):
            m.COMPONENTS[('txt2img',key)] = N(minimum=1,maximum=8 if key=='batch_size' else 150)
        m.COMPONENTS[('img2img','steps')] = N(minimum=1,maximum=150)
        out = [{'value':'model'}] + [{'value':20,'__type__':'update'} for _ in range(25)]
        out[24].update(maximum=81,minimum=1,label='Frames')
        with patch.object(opts,'model_memory_batch_size',True,create=True):
            result = m.patch_preset(lambda p:out,layout)('new')
        self.assertEqual(result[3]['value'],9)
        self.assertEqual(result[5]['value'],12)
        self.assertEqual(result[18]['value'],3)
        self.assertEqual(result[24]['value'],41)
        self.assertEqual(result[24]['label'],'Frames')
        self.assertEqual(result[7],out[7])
        self.assertEqual(result[13],out[13])
        self.assertEqual(out[3]['value'],20)
        out[0]={'value':'unknown'}
        self.assertIs(m.patch_preset(lambda p:out,layout)('new'),out)

if __name__=='__main__':unittest.main()
