import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, Model
from tensorflow_model_optimization.sparsity import keras as sparsity
# Corrected import for quantization
import tensorflow_model_optimization as tfmot
import threading
import time
import queue

class AdaptiveStreamProcessor:
    """Comprehensive class for processing streaming data using optimization techniques"""
    
    def __init__(self,
                 bmod,
                 ish,
                 ncl,
                 bsz=32,
                 pth=0.5,
                 qbit=8,
                 econf=0.8,
                 rmi=5.0):
        """Processor initialization"""
        self.ish = ish
        self.ncl = ncl
        self.bsz = bsz
        self.pth = pth
        self.qbit = qbit
        self.econf = econf
        # Metrics
        self.mets = {
            'lat': [],
            'tput': [],
            'acc': [],
            'mem': []
        }
        # Data queue
        self.dq = queue.Queue(maxsize=1000)
        # Creating the model
        self.mod = self._build_opt_model(bmod)
        # Monitoring
        self.mi = rmi
        self.stop = False
        self.rmt = threading.Thread(
            target=self._mon_res
        )
        self.rmt.daemon = True
        # Counter
        self.pb = 0
        # State
        self.cs = {
            'cpu': 0.0,
            'mem': 0.0,
            'lat': 0.0,
            'bsz': self.bsz,
            'eer': 0.0
        }

    def _build_opt_model(self, bmod):
        """Builds an optimized model"""
        # Pruning
        try:
            pp = {
                'pruning_schedule': sparsity.PolynomialDecay(
                    initial_sparsity=0.0,
                    final_sparsity=self.pth,
                    begin_step=0,
                    end_step=1000,
                    frequency=100
                )
            }
            pmod = sparsity.prune_low_magnitude(
                bmod, **pp
            )
        except Exception as e:
            print(f"Pruning error: {e}")
            pmod = bmod

        # Quantization
        if self.qbit == 8:
            # Using the correct import path for quantization
            try:
                # Attempt to use the TFLite quantization API
                converter = tf.lite.TFLiteConverter.from_keras_model(pmod)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                tflite_model = converter.convert()
                # Here we would load the TFLite model, but for the example we simply use the original
                qmod = pmod
            except Exception as e:
                print(f"Quantization error: {e}")
                qmod = pmod
        else:
            qmod = pmod

        # Early exits
        emod = self._add_ex(qmod)
        
        # Compilation
        emod.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return emod

    def _add_ex(self, mod):
        """Adds early exits"""
        inp = mod.input
        outs = []
        iouts = []
        
        # Exit points
        exps = []
        cls = [i for i, lyr in enumerate(mod.layers)
              if isinstance(lyr, layers.Conv2D)]
        if len(cls) >= 3:
            exps = [
                cls[len(cls) // 3],
                cls[2 * len(cls) // 3]
            ]
            
        # Iteration through layers
        for i, lyr in enumerate(mod.layers):
            if i == 0:
                x = lyr(inp)
            else:
                x = lyr(x)
                
            # Early exits
            if i in exps:
                ex = layers.GlobalAveragePooling2D()(x)
                ex = layers.Dense(512, activation='relu')(ex)
                ex = layers.Dropout(0.5)(ex)
                eout = layers.Dense(self.ncl,
                                   activation='softmax',
                                   name=f'ex_{i}')(ex)
                iouts.append(eout)
                
        # Final output
        outs = iouts + [mod.output]
        
        # Model with outputs
        emod = Model(inputs=inp, outputs=outs)
        
        return emod

    def _mon_res(self):
        """Resource monitoring"""
        import psutil
        
        while not self.stop:
            # Resource metrics
            cpu = psutil.cpu_percent(interval=1)
            mem = psutil.virtual_memory().percent
            
            # State update
            self.cs['cpu'] = cpu
            self.cs['mem'] = mem
            
            # Adaptation
            self._adapt(cpu, mem)
            
            # Wait
            time.sleep(self.mi)
            
    def _adapt(self, cpu, mem):
        """Adapts parameters"""
        # Batch size
        if cpu > 80 or mem > 80:
            self.bsz = max(1, self.bsz // 2)
        elif cpu < 30 and mem < 50:
            self.bsz = min(128, self.bsz * 2)
            
        # Exit threshold
        if cpu > 70:
            self.econf = max(0.6, self.econf - 0.05)
        else:
            self.econf = min(0.9, self.econf + 0.02)
            
        # State update
        self.cs['bsz'] = self.bsz
        
    def proc_batch(self, bdat, blbl=None):
        """Processing a batch of data"""
        st = time.time()
        
        # Prediction
        preds = self.mod.predict(bdat, batch_size=self.bsz)
        
        # Processing for early exits
        if isinstance(preds, list):
            fp = []
            elu = []
            for i in range(len(bdat)):
                uee = False
                for ei in range(len(preds) - 1):
                    ec = np.max(preds[ei][i])
                    if ec >= self.econf:
                        fp.append(preds[ei][i])
                        elu.append(ei)
                        uee = True
                        break
                if not uee:
                    fp.append(preds[-1][i])
                    elu.append(len(preds) - 1)
            fp = np.array(fp)
            eer = sum(l < len(preds) - 1 for l in elu) / len(bdat)
            self.cs['eer'] = eer
        else:
            fp = preds
            self.cs['eer'] = 0.0
            
        # Metrics
        et = time.time()
        lat = (et - st) * 1000  # ms
        tput = len(bdat) / (et - st)  # proc/s
        
        # Accuracy
        acc = None
        if blbl is not None:
            pc = np.argmax(fp, axis=1)
            acc = np.mean(pc == blbl)
            
        # Metrics update
        self.mets['lat'].append(lat)
        self.mets['tput'].append(tput)
        if acc is not None:
            self.mets['acc'].append(acc)
            
        # Counter
        self.pb += 1
        
        # Average latency
        self.cs['lat'] = np.mean(self.mets['lat'][-10:])
        
        # Result
        res = {
            'pred': fp,
            'lat': lat,
            'tput': tput,
            'acc': acc,
            'bsz': self.bsz,
            'eer': self.cs['eer']
        }
        
        return res
    
    def start(self):
        """Starting the processor"""
        print("Starting AdaptiveStreamProcessor...")
        self.stop = False
        self.rmt.start()
        
    def stop_proc(self):
        """Stopping the processor"""
        print("Stopping AdaptiveStreamProcessor...")
        self.stop = True
        if self.rmt.is_alive():
            self.rmt.join(timeout=1.0)
            
    def get_mets(self):
        """Metrics summary"""
        smry = {
            'avg_lat': np.mean(self.mets['lat']) if self.mets['lat'] else 0,
            'avg_tput': np.mean(self.mets['tput']) if self.mets['tput'] else 0,
            'avg_acc': np.mean(self.mets['acc']) if self.mets['acc'] else 0,
            'pb': self.pb,
            'cs': self.cs
        }
        
        return smry

