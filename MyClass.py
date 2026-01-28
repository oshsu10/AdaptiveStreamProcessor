class AdaptiveEarlyExitModel(tf.keras.Model):
    def __init__(self, bmd, ths=[0.8, 0.9, 0.95]):
        super().__init__()
        self.bm = bmd
        self.exs = []
        for i, lyr in enumerate(self.bm.layers):
            if i > 0 and i % 3 == 0 and i < len(self.bm.layers) - 2:
                ex = self._mk_ex(lyr)
                self.exs.append((i, ex))
        self.ths = ths
        
    def _mk_ex(self, lyr):
        in_sh = lyr.output_shape
        x = tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Input(shape=in_sh[1:]))
        x = tf.keras.layers.Dense(64, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        out = tf.keras.layers.Dense(10, activation='softmax')(x)
        ex = tf.keras.Model(inputs=tf.keras.layers.Input(shape=in_sh[1:]), outputs=out)
        return ex
        
    def call(self, inp, tr=False):
        x = inp
        eos = []
        
        for i, lyr in enumerate(self.bm.layers):
            x = lyr(x, training=tr)
            
            for ei, ex in self.exs:
                if i == ei:
                    eo = ex(x)
                    eos.append(eo)
                    
                    if not tr:
                        cf = self._calc_cf(eo)
                        ti = min(len(eos) - 1, len(self.ths) - 1)
                        if cf >= self.ths[ti]:
                            return eo
                            
        return self.bm.layers[-1](x)
        
    def _calc_cf(self, out):
        return tf.reduce_max(out, axis=1)
