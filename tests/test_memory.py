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
        self.assertEqual(m.patch_preset(lambda p:out)('x')[3]['value'],8)
        self.assertEqual(out[3]['value'],20)
if __name__=='__main__':unittest.main()
