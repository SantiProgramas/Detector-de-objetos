#include <iostream>
#include <fstream>
#include <sstream>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

using namespace std;
using namespace cv;
using namespace dnn;

// Configuración del modelo YOLOv4
const float INPUT_WIDTH = 608.0;  // Aumentado para YOLOv4
const float INPUT_HEIGHT = 608.0;
const float SCORE_THRESHOLD = 0.5;
const float NMS_THRESHOLD = 0.4;
const float CONFIDENCE_THRESHOLD = 0.5;

// Estructura para almacenar las detecciones
struct Detection {
    int class_id;
    float confidence;
    Rect box;
};

class YOLOv4Detector {
private:
    Net net;
    vector<string> class_names;
    vector<Scalar> colors;
    vector<string> output_names;

public:
    // Constructor
    YOLOv4Detector(const string& model_path, const string& config_path, const string& classes_path) {
        // Cargar el modelo
        try {
            net = readNetFromDarknet(config_path, model_path);
            if (net.empty()) {
                throw runtime_error("No se pudo cargar la red neuronal");
            }

            net.setPreferableBackend(DNN_BACKEND_OPENCV);
            net.setPreferableTarget(DNN_TARGET_CPU);

            // Obtener nombres de las capas de salida
            output_names = net.getUnconnectedOutLayersNames();
            cout << "Capas de salida: " << output_names.size() << endl;

        }
        catch (const exception& e) {
            cerr << "Error cargando el modelo: " << e.what() << endl;
            throw;
        }

        // Cargar nombres de clases
        ifstream ifs(classes_path.c_str());
        string line;
        while (getline(ifs, line)) {
            if (!line.empty()) {
                class_names.push_back(line);
            }
        }

        // Generar colores aleatorios para cada clase
        RNG rng(0xFFFFFFFF);
        for (int i = 0; i < class_names.size(); i++) {
            colors.push_back(Scalar(rng.uniform(0, 255), rng.uniform(0, 255), rng.uniform(0, 255)));
        }

        cout << "Modelo YOLOv4 cargado exitosamente" << endl;
        cout << "Clases disponibles: " << class_names.size() << endl;
    }

    // Preprocesamiento de la imagen
    Mat preprocess(Mat& input_image) {
        Mat blob;
        blobFromImage(input_image, blob, 1. / 255., Size(INPUT_WIDTH, INPUT_HEIGHT), Scalar(0, 0, 0), true, false);
        return blob;
    }

    // Detección de objetos
    vector<Detection> detect(Mat& input_image) {
        Mat blob = preprocess(input_image);
        net.setInput(blob);

        vector<Mat> outputs;
        net.forward(outputs, output_names);

        cout << "Número de salidas: " << outputs.size() << endl;
        for (size_t i = 0; i < outputs.size(); ++i) {
            cout << "Salida " << i << ": " << outputs[i].size << endl;
        }

        return postprocess(input_image, outputs);
    }

    // Getters por referencia constante
    const vector<string>& getClassNames() const {
        return class_names;
    }

    const vector<Scalar>& getColors() const {
        return colors;
    }

private:
    // Postprocesamiento de las detecciones - CORREGIDO
    vector<Detection> postprocess(Mat& input_image, vector<Mat>& outputs) {
        vector<int> class_ids;
        vector<float> confidences;
        vector<Rect> boxes;

        // Factor de escala
        float x_factor = input_image.cols / INPUT_WIDTH;
        float y_factor = input_image.rows / INPUT_HEIGHT;

        // Procesar cada salida
        for (const Mat& output : outputs) {
            // Verificar las dimensiones de la salida
            cout << "Dimensiones de salida: " << output.dims << endl;
            if (output.dims == 3) {
                // Formato típico: [detections, 1, 85]
                processOutput3D(output, x_factor, y_factor, class_ids, confidences, boxes);
            }
            else if (output.dims == 2) {
                // Formato alternativo: [1, N*85]
                processOutput2D(output, x_factor, y_factor, class_ids, confidences, boxes);
            }
            else {
                cerr << "Formato de salida no reconocido" << endl;
            }
        }

        cout << "Detecciones antes de NMS: " << boxes.size() << endl;

        // Aplicar Non-Maximum Suppression
        vector<int> indices;
        if (!boxes.empty()) {
            NMSBoxes(boxes, confidences, SCORE_THRESHOLD, NMS_THRESHOLD, indices);
        }

        vector<Detection> detections;
        for (int idx : indices) {
            Detection det;
            det.class_id = class_ids[idx];
            det.confidence = confidences[idx];
            det.box = boxes[idx];
            detections.push_back(det);
        }

        return detections;
    }

    void processOutput3D(const Mat& output, float x_factor, float y_factor,
        vector<int>& class_ids, vector<float>& confidences, vector<Rect>& boxes) {
        // Formato: [detections, 1, 85] donde 85 = [x, y, w, h, confidence, class_scores...]
        const int dimensions = output.size[2]; // debería ser 85
        const int total_detections = output.size[1];

        cout << "Procesando salida 3D - Detecciones: " << total_detections << ", Dimensiones: " << dimensions << endl;

        // Verificar dimensiones
        if (dimensions != class_names.size() + 5) {
            cerr << "Advertencia: Dimensiones esperadas: " << (class_names.size() + 5)
                << ", obtenidas: " << dimensions << endl;
        }

        for (int i = 0; i < total_detections; ++i) {
            // Obtener puntero a la detección actual
            const float* data = output.ptr<float>(0, i);

            float confidence = data[4];
            if (confidence >= CONFIDENCE_THRESHOLD) {
                // Encontrar la clase con mayor puntuación
                int class_id = -1;
                float max_score = 0.0f;

                for (int j = 5; j < dimensions; ++j) {
                    if (data[j] > max_score) {
                        max_score = data[j];
                        class_id = j - 5;
                    }
                }

                if (max_score > SCORE_THRESHOLD && class_id >= 0 && class_id < class_names.size()) {
                    confidences.push_back(confidence);
                    class_ids.push_back(class_id);

                    // Coordenadas del bounding box
                    float center_x = data[0] * x_factor;
                    float center_y = data[1] * y_factor;
                    float width = data[2] * x_factor;
                    float height = data[3] * y_factor;

                    // Calcular esquinas
                    int left = int(center_x - width / 2);
                    int top = int(center_y - height / 2);

                    boxes.push_back(Rect(left, top, int(width), int(height)));
                }
            }
        }
    }

    void processOutput2D(const Mat& output, float x_factor, float y_factor,
        vector<int>& class_ids, vector<float>& confidences, vector<Rect>& boxes) {
        // Formato: [1, N*85] - aplanado
        const int dimensions = class_names.size() + 5;
        const int total_elements = output.total();
        const int total_detections = total_elements / dimensions;

        cout << "Procesando salida 2D - Detecciones: " << total_detections << endl;

        const float* data = output.ptr<float>();

        for (int i = 0; i < total_detections; ++i) {
            const float* detection = data + (i * dimensions);
            float confidence = detection[4];

            if (confidence >= CONFIDENCE_THRESHOLD) {
                // Encontrar la clase con mayor puntuación
                int class_id = -1;
                float max_score = 0.0f;

                for (int j = 5; j < dimensions; ++j) {
                    if (detection[j] > max_score) {
                        max_score = detection[j];
                        class_id = j - 5;
                    }
                }

                if (max_score > SCORE_THRESHOLD && class_id >= 0 && class_id < class_names.size()) {
                    confidences.push_back(confidence);
                    class_ids.push_back(class_id);

                    // Coordenadas del bounding box
                    float center_x = detection[0] * x_factor;
                    float center_y = detection[1] * y_factor;
                    float width = detection[2] * x_factor;
                    float height = detection[3] * y_factor;

                    // Calcular esquinas
                    int left = int(center_x - width / 2);
                    int top = int(center_y - height / 2);

                    boxes.push_back(Rect(left, top, int(width), int(height)));
                }
            }
        }
    }
};

// Función para dibujar las detecciones
void draw_detections(Mat& image, const vector<Detection>& detections,
    const vector<string>& class_names, const vector<Scalar>& colors) {
    for (const Detection& det : detections) {
        int class_id = det.class_id;
        Rect box = det.box;

        // Asegurarse de que el bounding box esté dentro de la imagen
        box.x = max(0, box.x);
        box.y = max(0, box.y);
        box.width = min(box.width, image.cols - box.x);
        box.height = min(box.height, image.rows - box.y);

        // Dibujar bounding box
        rectangle(image, box, colors[class_id], 3);

        // Crear etiqueta
        string label = class_names[class_id] + ": " + format("%.2f", det.confidence);

        // Calcular tamaño del texto
        int baseline;
        Size label_size = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);

        // Dibujar fondo para el texto
        Rect text_bg(box.x, box.y - label_size.height - 10,
            label_size.width, label_size.height + 10);

        // Asegurarse de que el fondo del texto esté dentro de la imagen
        if (text_bg.y < 0) {
            text_bg.y = box.y + box.height;
        }

        rectangle(image, text_bg, colors[class_id], FILLED);

        // Dibujar texto
        putText(image, label,
            Point(box.x, text_bg.y + label_size.height + 5),
            FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 0, 0), 2);
    }
}

// Función para procesar una imagen individual
void processImage(const string& image_path, YOLOv4Detector& detector) {
    cout << "\n=== Procesando imagen: " << image_path << " ===" << endl;

    // Cargar imagen
    Mat image = imread(image_path);
    if (image.empty()) {
        cerr << "Error: No se pudo cargar la imagen " << image_path << endl;
        return;
    }

    cout << "Imagen cargada - Dimensiones: " << image.cols << "x" << image.rows << endl;

    // Realizar detección
    vector<Detection> detections = detector.detect(image);

    cout << "Objetos detectados después de NMS: " << detections.size() << endl;

    // Mostrar información de las detecciones
    const vector<string>& class_names = detector.getClassNames();
    for (const auto& det : detections) {
        cout << " - " << class_names[det.class_id]
            << " (Confianza: " << det.confidence << ")"
            << " Posición: [" << det.box.x << ", " << det.box.y
            << ", " << det.box.width << ", " << det.box.height << "]" << endl;
    }

    // Dibujar resultados
    Mat result_image = image.clone();
    draw_detections(result_image, detections, detector.getClassNames(), detector.getColors());

    // Mostrar resultado
    string window_name = "Detección YOLOv4 - " + image_path;
    namedWindow(window_name, WINDOW_NORMAL);
    resizeWindow(window_name, 800, 600);
    imshow(window_name, result_image);

    // Guardar resultado
    string output_path = "resultado_" + image_path;
    if (imwrite(output_path, result_image)) {
        cout << "Resultado guardado como: " << output_path << endl;
    }
    else {
        cerr << "Error al guardar: " << output_path << endl;
    }

    cout << "Presione cualquier tecla para continuar..." << endl;
    waitKey(0);
    destroyWindow(window_name);
}

// Función para mostrar información del modelo
void showModelInfo(YOLOv4Detector& detector) {
    cout << "\n=== INFORMACIÓN DEL MODELO YOLOv4 ===" << endl;
    const vector<string>& class_names = detector.getClassNames();
    cout << "Clases disponibles (" << class_names.size() << "):" << endl;

    // Mostrar las primeras 15 clases como ejemplo
    for (int i = 0; i < min(15, (int)class_names.size()); i++) {
        cout << "  " << i << ": " << class_names[i] << endl;
    }
    if (class_names.size() > 15) {
        cout << "  ... y " << class_names.size() - 15 << " más" << endl;
    }
    cout << "======================================" << endl;
}

int main() {
    // Rutas de los archivos del modelo
    string model_path = "yolov4.weights";
    string config_path = "yolov4.cfg";
    string classes_path = "coco.names";

    // Verificar existencia de archivos
    ifstream model_file(model_path);
    ifstream config_file(config_path);
    ifstream classes_file(classes_path);

    if (!model_file.good()) {
        cerr << "Error: No se pudo encontrar " << model_path << endl;
        cerr << "Descargar desde: https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights" << endl;
        return -1;
    }
    if (!config_file.good()) {
        cerr << "Error: No se pudo encontrar " << config_path << endl;
        cerr << "Descargar desde: https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4.cfg" << endl;
        return -1;
    }
    if (!classes_file.good()) {
        cerr << "Error: No se pudo encontrar " << classes_path << endl;
        cerr << "Descargar desde: https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names" << endl;
        return -1;
    }

    cout << "Inicializando detector YOLOv4..." << endl;

    try {
        // Inicializar detector
        YOLOv4Detector detector(model_path, config_path, classes_path);

        // Mostrar información del modelo
        showModelInfo(detector);

        // Procesar imágenes
        vector<string> image_paths = { "prueba1.jpg", "prueba2.jpg", "prueba4.jpg" };

        for (const string& image_path : image_paths) {
            ifstream test_file(image_path);
            if (test_file.good()) {
                processImage(image_path, detector);
            }
            else {
                cout << "Imagen no encontrada: " << image_path << endl;
            }
        }

        cout << "\nProcesamiento completado. ¡Gracias por usar el detector YOLOv4!" << endl;

    }
    catch (const exception& e) {
        cerr << "Error durante la ejecución: " << e.what() << endl;
        return -1;
    }

    return 0;
}