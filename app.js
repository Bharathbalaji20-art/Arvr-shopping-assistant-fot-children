let model;
const video = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

async function loadModel() {
    model = await tf.loadGraphModel('tfjs_model/model.json'); // put your TFJS model path
    console.log('Model loaded');
    startWebcam();
}

async function startWebcam() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "environment" }, // back camera on phones
            audio: false
        });
        video.srcObject = stream;

        video.onloadedmetadata = () => {
            video.play();
            detectFrame();
        };
    } catch (err) {
        console.error("Error accessing webcam: ", err);
        alert("Cannot access webcam. Make sure HTTPS or localhost is used.");
    }
}

async function detectFrame() {
    tf.engine().startScope();

    const tensor = tf.browser.fromPixels(video)
        .resizeBilinear([640, 640])
        .expandDims(0)
        .div(255);

    const predictions = await model.executeAsync(tensor);

    drawBoxes(predictions);
    tf.engine().endScope();

    requestAnimationFrame(detectFrame);
}

function drawBoxes(predictions) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const boxes = predictions[0].arraySync(); // adjust depending on your model output

    boxes.forEach(box => {
        const [x, y, w, h, score, classId] = box;
        if (score > 0.5) {
            ctx.strokeStyle = 'red';
            ctx.lineWidth = 2;
            ctx.strokeRect(x, y, w, h);
            ctx.fillStyle = 'red';
            ctx.fillText(`Class ${classId} ${Math.round(score * 100)}%`, x, y > 10 ? y - 5 : 10);
        }
    });
}

loadModel();
