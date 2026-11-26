# Modelos con datos peruanos

Modelos ajustados solo con datos del Perú: el conjunto propio de La Convención
(1 224 parches) y los 838 parches peruanos marcados por el asesor (L4SPe).

```
unet_laconvencion.onnx / .json            U-Net ResNet-34, umbral 0.45 (recomendado)
deeplabv3plus_laconvencion.onnx / .json   DeepLabV3+ ResNet-34, umbral 0.70
```

El servicio del proyecto peruano los lee con `CARPETA_MODELOS=modelos_peru`.
Los modelos de Landslide4Sense siguen en `modelos/` para el servicio original.
