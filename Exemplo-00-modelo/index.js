import tf, { Optimizer }  from '@tensorflow/tfjs';

async function trainModel(inputXs, outputYs) {
    const model = tf.sequential()

    // Primeira camada da rede:
    // entrada de 7 posições (idade normalizada + 3 cores + 3 localizacoes)

    // 80 neurônios: aqui eu coloquei tudo isso pq tem pouca base de treino
    // quanto mais neurônios, mais complexidade a rede pode aprender
    // e consequentemente, mais processamento ela vai usar

    // a ReLu age como um filtro:
    // é como se ela somente deixasse os dados interessantes e seguirem viagem na rede
    // Se a informaçãol chegou nesse neurônio é positiva, passa para frente 
    // Se for zero ou negativa, pode jogar fora, não vai servir pra nada
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu' }))

    // Saída: 3 neurônios
    // um para cada categoria (premium, medium, basic)
    // activation: softmax que normaliza a saída em probabilidades
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }))

    // Compilando o modelo
    // optimizer Adam (Adaptive Moment Estimation)
    // treinador pessoal moderno para redes neurais:
    // ajusta os pesos de forma eficiente e inteligente
    // ele aprende com o histórico de erros e acertos
    // loss: 'categocalCrossentropy':
    // ele compara o que o modelo acha (os scores de cada categoria)
    // com a resposta certa
    // por exemplo: a categoria premium será sempre o [1, 0, 0]    
    
    // quanto mais distante da previsão do modelo da resposta correta
    // maior o erro (loss)
    // Exemplo classico: classificação de imagens, recomendação, categorização de
    // usuário
    // qualquer coisa em que a resposta certa é "apenas uma entre várias possíveis
    
    model.compile({ 
        optimizer: 'adam', 
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    } )

    // Treinamento do modelo
    // verbose: desabilita o xog interno (e usa só callback)
    // epochs: quantidade de veses que vai rodar no dataset
    // shuffle: embaralha os dados, para evitar viés (víciosn)
    await model.fit (
        inputXs,
        outputYs,
        {
            verbose: 0,
            epochs: 100,
            shuffle: true,
            callbacks: {
                onEpochEnd: (epoch,log) => console.log(
                    `Epoch: ${epoch}: loss = ${log.loss}`
                )
                
            }
        }
    )

    return model

}

async function predict(model, pessoa) {
    // transformar o array js para o tensor (tfjs)
    const tfInput = tf.tensor2d(pessoa)

    // fazer a predição: o output será um vetor de 3 probabilidades
    const pred = model.predict(tfInput)
    const predArray = await pred.array() 
    //console.log(predArray)
   return predArray[0].map((prob, index) => ({
       index,
      prob
    }))
}

// Exemplo de pessoas para treino (cada pessoa com idade, cor e localizaÃ§Ã£o)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "SÃ£o Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores jÃ¡ normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, SÃ£o Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numÃ©ricos, como a rede neural sÃ³ entende nÃºmeros.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saÃ­da (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

const model = await trainModel(inputXs,outputYs)

const pessoa = { nome: 'zé', idade: 28, cor: 'verde', localizacao: "Curitiba" }
// Normalizando a idade da nova pessoa usando o mesmo padrão do treino
// Exemplo: idade_min = 25, idade_max = 40, então (28 - 25) / (40 - 25) = 8.2

const pessoaTensorNormalizado = [
    [
        0.2, // idade normalizada
        1,   // cor azul
        0,   // cor vermelho
        0,   // cor verde
        0,   // localização São Paulo 
        1,   // localização Rio
        0    // localização Curitiba
    ]
]

const predictions = await predict(model, pessoaTensorNormalizado)
const results = predictions
    .sort((a, b) => b.prob - a.prob)
    .map(p => `${labelsNomes[p.index]} (${(p.prob * 100).toFixed(2)}%)`)
    .join('\n')
console.log(results)

