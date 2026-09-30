"""Import-safe, manuscript-compatible M1 and M4 builders and masked training."""
import time
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers as L
from sklearn.preprocessing import StandardScaler
from revision_data import features, invlog


@tf.keras.utils.register_keras_serializable(package='Revision')
def masked_mse(y_true, y_pred):
    target, mask = y_true[...,0], y_true[...,1]
    loss = tf.reduce_sum(tf.square(target-y_pred[...,0])*mask,axis=-1)
    return loss/tf.maximum(tf.reduce_sum(mask,axis=-1),1.)


def reset(seed, threads=12):
    tf.keras.backend.clear_session()
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def film(x, scalar, width):
    emb = L.Dense(64, activation='relu')(scalar)
    gamma = L.Dense(width, bias_initializer='ones')(emb)
    beta = L.Dense(width, bias_initializer='zeros')(emb)
    # Same affine FiLM convention as the existing model builders.
    return L.Add()([L.Multiply()([x,L.Reshape((1,width))(gamma)]), L.Reshape((1,width))(beta)])


def build(name, n):
    seq, mu = L.Input((n,4),name='sequence'), L.Input((1,),name='tabor')
    x = seq
    if name.startswith('M1'):
        if name == 'M1-concat':
            x = L.Concatenate()([x,L.RepeatVector(n)(mu)])
        x = L.LSTM(256,return_sequences=True)(x)
        x = L.Dropout(.05)(x)
        x = L.LSTM(128,return_sequences=True)(x)
        x = L.Dropout(.05)(x)
        if name == 'M1-film':
            x = film(x,mu,128)
    elif name.startswith('M4'):
        for width,dilation in zip([64,64,128,128],[1,2,4,8]):
            residual = x if x.shape[-1] == width else L.Conv1D(width,1,padding='same')(x)
            for _ in range(2):
                x = L.Conv1D(width,3,padding='causal',dilation_rate=dilation)(x)
                x = L.LayerNormalization()(x)
                x = L.Activation('relu')(x)
                x = L.Dropout(.1)(x)
            x = L.Add()([residual,x])
        if name == 'M4-concat':
            x = L.Concatenate()([x,L.RepeatVector(n)(mu)])
        elif name == 'M4-film':
            x = film(x,mu,128)
        else:
            raise ValueError(name)
    else:
        raise ValueError(name)
    x = L.TimeDistributed(L.Dense(64,activation='relu'))(x)
    x = L.Dropout(.05)(x)
    out = L.TimeDistributed(L.Dense(1))(x)
    model = tf.keras.Model([seq,mu],out,name=name.replace('-','_'))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),loss=masked_mse)
    return model


def fit_scalers(data, mu, train):
    seq,tab,y,mask = features(data,mu)
    return dict(seq=StandardScaler().fit(seq[train].reshape(-1,4)),
                tab=StandardScaler().fit(tab[train]),
                y=StandardScaler().fit(y[train][mask[train].astype(bool)][:,None]))


def prepare_inputs(data, mu, scalers, ablation='full'):
    seq,tab,y,mask=features(data,mu)
    seq=scalers['seq'].transform(seq.reshape(-1,4)).reshape(seq.shape).astype('float32')
    tab=scalers['tab'].transform(tab).astype('float32')
    y=scalers['y'].transform(y.reshape(-1,1)).reshape(y.shape).astype('float32')
    if ablation=='no_velocity':seq[:,:,2]=0
    elif ablation=='no_edge':seq[:,:,3]=0
    elif ablation=='no_mu':tab[:]=0
    elif ablation=='time_indentation':seq[:,:,2:]=0
    elif ablation!='full':raise ValueError(ablation)
    return [seq,tab],np.stack([y,mask],axis=-1).astype('float32')


def prediction(model, inputs, scalers, batch=64):
    y=model.predict(inputs,batch_size=batch,verbose=0)[...,0]
    log_w=scalers['y'].inverse_transform(y.reshape(-1,1)).reshape(y.shape)
    return invlog(log_w)


class EpochLog(tf.keras.callbacks.Callback):
    def __init__(self, run_id, path):
        super().__init__()
        self.run_id,self.path=run_id,path
        self.rows=[]
    def on_train_begin(self,logs=None):self.start=time.perf_counter()
    def on_epoch_end(self,epoch,logs=None):
        from revision_data import write_json
        row=dict(epoch=epoch+1,elapsed_seconds=time.perf_counter()-self.start,
                 learning_rate=float(self.model.optimizer.learning_rate.numpy()),
                 **{k:float(v) for k,v in logs.items() if k!='learning_rate'})
        self.rows.append(row)
        write_json(self.path,self.rows)
        if epoch==0 or (epoch+1)%10==0:
            print(f'[{self.run_id}] epoch {epoch+1}: loss={row["loss"]:.5g}, val={row["val_loss"]:.5g}, elapsed={row["elapsed_seconds"]/60:.1f} min',flush=True)
