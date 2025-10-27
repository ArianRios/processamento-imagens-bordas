import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ==================================================================
# FUNÇÕES AUXILIARES
# ==================================================================

def convolucao_2d(imagem, kernel):
    """
    Realiza convolução 2D manualmente.
    """
    linhas_img, colunas_img = imagem.shape
    linhas_kernel, colunas_kernel = kernel.shape
    
    pad_linhas = linhas_kernel // 2
    pad_colunas = colunas_kernel // 2
    
    imagem_pad = np.pad(imagem, ((pad_linhas, pad_linhas), (pad_colunas, pad_colunas)), mode='edge')
    resultado = np.zeros_like(imagem, dtype=np.float64)
    
    for i in range(linhas_img):
        for j in range(colunas_img):
            regiao = imagem_pad[i:i+linhas_kernel, j:j+colunas_kernel]
            resultado[i, j] = np.sum(regiao * kernel)
    
    return resultado


def normalizar(imagem):
    """
    Normaliza imagem para o intervalo [0, 255].
    """
    val_min = np.min(imagem)
    val_max = np.max(imagem)
    
    if val_max - val_min == 0:
        return np.zeros_like(imagem, dtype=np.uint8)
    
    imagem_norm = ((imagem - val_min) / (val_max - val_min)) * 255
    return imagem_norm.astype(np.uint8)


# ==================================================================
# 1. LAPLACIANO
# ==================================================================

def laplaciano(imagem):
    """
    Detector de bordas usando segunda derivada.
    """
    kernel = np.array([
        [0,  1, 0],
        [1, -4, 1],
        [0,  1, 0]
    ], dtype=np.float64)
    
    resultado = convolucao_2d(imagem, kernel)
    resultado = np.abs(resultado)
    
    return normalizar(resultado)


# ==================================================================
# 2. SOBEL
# ==================================================================

def sobel(imagem):
    """
    Detector de bordas usando gradiente.
    """
    kernel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)
    
    kernel_y = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float64)
    
    gradiente_x = convolucao_2d(imagem, kernel_x)
    gradiente_y = convolucao_2d(imagem, kernel_y)
    
    magnitude = np.sqrt(gradiente_x**2 + gradiente_y**2)
    direcao = np.arctan2(gradiente_y, gradiente_x)
    
    return normalizar(magnitude), magnitude, direcao


# ==================================================================
# 3. PREWITT
# ==================================================================

def prewitt(imagem):
    """
    Detector de bordas similar ao Sobel.
    """
    kernel_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float64)
    
    kernel_y = np.array([
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1]
    ], dtype=np.float64)
    
    gradiente_x = convolucao_2d(imagem, kernel_x)
    gradiente_y = convolucao_2d(imagem, kernel_y)
    
    magnitude = np.sqrt(gradiente_x**2 + gradiente_y**2)
    
    return normalizar(magnitude)


# ==================================================================
# 4. CANNY - ETAPA 1: FILTRO GAUSSIANO
# ==================================================================

def filtro_gaussiano(imagem, sigma=1.4):
    """
    Suaviza a imagem usando filtro gaussiano.
    """
    tamanho = 5
    kernel = np.zeros((tamanho, tamanho))
    centro = tamanho // 2
    
    soma = 0.0
    for i in range(tamanho):
        for j in range(tamanho):
            x = i - centro
            y = j - centro
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            soma += kernel[i, j]
    
    kernel = kernel / soma
    return convolucao_2d(imagem, kernel)


# ==================================================================
# 4. CANNY - ETAPA 2: SUPRESSÃO NÃO MÁXIMA
# ==================================================================

def supressao_nao_maxima(magnitude, direcao):
    """
    Mantém apenas máximos locais na direção do gradiente.
    """
    linhas, colunas = magnitude.shape
    resultado = np.zeros_like(magnitude)
    
    angulo = direcao * 180.0 / np.pi
    angulo[angulo < 0] += 180
    
    for i in range(1, linhas-1):
        for j in range(1, colunas-1):
            q = 255
            r = 255
            
            # Determinar direção
            if (0 <= angulo[i, j] < 22.5) or (157.5 <= angulo[i, j] <= 180):
                q = magnitude[i, j+1]
                r = magnitude[i, j-1]
            elif 22.5 <= angulo[i, j] < 67.5:
                q = magnitude[i+1, j-1]
                r = magnitude[i-1, j+1]
            elif 67.5 <= angulo[i, j] < 112.5:
                q = magnitude[i+1, j]
                r = magnitude[i-1, j]
            elif 112.5 <= angulo[i, j] < 157.5:
                q = magnitude[i-1, j-1]
                r = magnitude[i+1, j+1]
            
            # Manter apenas máximos
            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                resultado[i, j] = magnitude[i, j]
    
    return resultado


# ==================================================================
# 4. CANNY - ETAPA 3: HISTERESE
# ==================================================================

def histerese(imagem, limiar_baixo, limiar_alto):
    """
    Conecta bordas fracas às fortes.
    """
    linhas, colunas = imagem.shape
    resultado = np.zeros_like(imagem, dtype=np.uint8)
    
    # Classificar pixels
    bordas_fortes_i, bordas_fortes_j = np.where(imagem >= limiar_alto)
    bordas_fracas_i, bordas_fracas_j = np.where((imagem >= limiar_baixo) & (imagem < limiar_alto))
    
    # Marcar bordas fortes
    resultado[bordas_fortes_i, bordas_fortes_j] = 255
    
    # Conectar bordas fracas próximas às fortes
    for i in range(len(bordas_fracas_i)):
        y, x = bordas_fracas_i[i], bordas_fracas_j[i]
        if y > 0 and y < linhas-1 and x > 0 and x < colunas-1:
            if np.any(resultado[y-1:y+2, x-1:x+2] == 255):
                resultado[y, x] = 255
    
    return resultado


# ==================================================================
# 4. CANNY - FUNÇÃO PRINCIPAL
# ==================================================================

def canny(imagem, sigma=1.4, limiar_baixo=50, limiar_alto=150):
    """
    Detector de bordas Canny completo (4 etapas).
    """
    # Etapa 1: Suavização
    imagem_suavizada = filtro_gaussiano(imagem, sigma)
    
    # Etapa 2: Calcular gradiente
    _, magnitude, direcao = sobel(imagem_suavizada.astype(np.float64))
    
    # Etapa 3: Supressão não máxima
    imagem_suprimida = supressao_nao_maxima(magnitude, direcao)
    
    # Etapa 4: Histerese
    bordas = histerese(imagem_suprimida, limiar_baixo, limiar_alto)
    
    return bordas


# ==================================================================
# FUNÇÃO PARA VISUALIZAR TODOS OS MÉTODOS
# ==================================================================

def mostrar_resultados(imagem_original, bordas_lap, bordas_sob, bordas_pre, bordas_can):
    """
    Mostra os resultados de todos os métodos em uma figura.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(imagem_original, cmap='gray')
    axes[0, 0].set_title('Imagem Original')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(bordas_lap, cmap='gray')
    axes[0, 1].set_title('Laplaciano')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(bordas_sob, cmap='gray')
    axes[0, 2].set_title('Sobel')
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(bordas_pre, cmap='gray')
    axes[1, 0].set_title('Prewitt')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(bordas_can, cmap='gray')
    axes[1, 1].set_title('Canny')
    axes[1, 1].axis('off')
    
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('resultados_bordas.png', dpi=150, bbox_inches='tight')
    plt.show()


# ==================================================================
# EXEMPLO DE USO
# ==================================================================

# Carregar sua imagem
imagem = Image.open('C:/Users/arian/Desktop/segmentacao/image.png').convert('L')  # Converter para cinza
imagem_array = np.array(imagem, dtype=np.float64)

# Aplicar cada método
print("Aplicando Laplaciano...")
bordas_laplaciano = laplaciano(imagem_array)

print("Aplicando Sobel...")
bordas_sobel, _, _ = sobel(imagem_array)

print("Aplicando Prewitt...")
bordas_prewitt = prewitt(imagem_array)

print("Aplicando Canny...")
bordas_canny = canny(imagem_array)

# Mostrar resultados
mostrar_resultados(imagem_array, bordas_laplaciano, bordas_sobel, bordas_prewitt, bordas_canny)

print("✓ Concluído!")