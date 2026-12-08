import React, { useState, useEffect } from "react";

const HomePage = () => {
  const [formData, setFormData] = useState({
    model_type: "lgbm",          
    trans_date_trans_time: "",
    amt: "",
    category: "",
    gender: "M",
    city_pop: "",
    lat: "",
    long: "",
    merch_lat: "",
    merch_long: "",
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [categories, setCategories] = useState([]);
  const [error, setError] = useState("");

    // useEffect(() => {
    //   fetch("http://127.0.0.1:8000/labels")
    //     .then((res) => res.json())
    //     .then((data) => setCategories(data.categories))
    //     .catch(() => setError("Could not connect to backend. Is FastAPI running?"));
    // }, []);

    useEffect(() => {
      fetch(`${import.meta.env.VITE_API_URL}/labels`)
        .then((res) => res.json())
        .then((data) => setCategories(data.categories))
        .catch(() => setError("Could not connect to backend. Is FastAPI running?"));
    }, []);

  const handleChange = (e) => {
    setFormData({ ...formData, [e.target.name]: e.target.value });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setResult(null);
    setError("");

    // Format date → "2019-02-03 10:29:27" (24-hour)
    const date = new Date(formData.trans_date_trans_time);
    const formattedDate =
      date.getFullYear() + "-" +
      String(date.getMonth() + 1).padStart(2, "0") + "-" +
      String(date.getDate()).padStart(2, "0") + " " +
      String(date.getHours()).padStart(2, "0") + ":" +
      String(date.getMinutes()).padStart(2, "0") + ":" +
      String(date.getSeconds()).padStart(2, "0");

    // ✅ model_type is included so backend knows which model to use
    const payload = {
      model_type: formData.model_type,
      trans_date_trans_time: formattedDate,
      amt: parseFloat(formData.amt),
      category: formData.category,
      gender: formData.gender,
      city_pop: parseInt(formData.city_pop),
      lat: parseFloat(formData.lat),
      long: parseFloat(formData.long),
      merch_lat: parseFloat(formData.merch_lat),
      merch_long: parseFloat(formData.merch_long),
    };

    // try {
    //   const response = await fetch("http://127.0.0.1:8000/predict", {
    //     method: "POST",
    //     headers: { "Content-Type": "application/json" },
    //     body: JSON.stringify(payload),
    //   });
    try {
      const response = await fetch(`${import.meta.env.VITE_API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const err = await response.json();
        if (Array.isArray(err.detail)) {
          const messages = err.detail.map(e => `${e.loc.join(" → ")}: ${e.msg}`).join("\n");
          throw new Error(messages);
        }
        throw new Error(err.detail || "Server error");
      }

      const data = await response.json();
      setResult(data);

    } catch (err) {
      setError("error" + err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-indigo-100 via-white to-purple-200 flex justify-center items-center p-6">
      <div className="w-full max-w-6xl bg-white shadow-2xl rounded-3xl p-10">

        {/* Header */}
        <div className="text-center mb-10">
          <h1 className="text-4xl font-extrabold text-indigo-700">
            Credit Card Fraud Detection
          </h1>
          <p className="text-gray-600 mt-3 text-lg">
            Enter transaction details to predict fraud using LightGBM or MLP.
          </p>
          {error && !result && (
            <p className="mt-3 text-red-500 font-medium">{error}</p>
          )}
        </div>

        <form onSubmit={handleSubmit} className="space-y-8">

          {/* ✅ Model Selector */}
          <div>
            <label className="block text-lg font-semibold text-gray-700 mb-2">
              Choose Prediction Model
            </label>
            <div className="grid grid-cols-2 gap-4">
              <button
                type="button"
                onClick={() => setFormData({ ...formData, model_type: "lgbm" })}
                className={`p-4 rounded-xl border-2 font-bold text-lg transition duration-200 ${formData.model_type === "lgbm"
                    ? "border-indigo-600 bg-indigo-50 text-indigo-700"
                    : "border-gray-200 bg-white text-gray-500 hover:border-indigo-300"
                  }`}
              >
                LightGBM
              </button>
              <button
                type="button"
                onClick={() => setFormData({ ...formData, model_type: "mlp" })}
                className={`p-4 rounded-xl border-2 font-bold text-lg transition duration-200 ${formData.model_type === "mlp"
                    ? "border-indigo-600 bg-indigo-50 text-indigo-700"
                    : "border-gray-200 bg-white text-gray-500 hover:border-indigo-300"
                  }`}
              >
                MLP Neural Network
              </button>
            </div>
            <p className="text-sm text-gray-400 mt-2 text-center">
              Selected: <span className="font-semibold text-indigo-600">
                {formData.model_type === "lgbm" ? "LightGBM Classifier" : "MLP Neural Network"}
              </span>
            </p>
          </div>

          {/* Input Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">

            {/* Transaction Date & Time */}
            <div>
              <label className="block font-medium text-gray-700">Transaction Date & Time</label>
              <input
                type="datetime-local"
                step="1"
                name="trans_date_trans_time"
                value={formData.trans_date_trans_time}
                onChange={handleChange}
                className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>

            {/* Category */}
            <div>
              <label className="block font-medium text-gray-700">Category</label>
              {categories.length > 0 ? (
                <select
                  name="category"
                  value={formData.category}
                  onChange={handleChange}
                  className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                  required
                >
                  <option value="">-- Select Category --</option>
                  {categories.map((cat) => (
                    <option key={cat} value={cat}>{cat}</option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  name="category"
                  value={formData.category}
                  onChange={handleChange}
                  placeholder="e.g. misc_net"
                  className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                  required
                />
              )}
            </div>

            {/* Amount */}
            <div>
              <label className="block font-medium text-gray-700">Transaction Amount ($)</label>
              <input
                type="number"
                step="0.01"
                name="amt"
                value={formData.amt}
                onChange={handleChange}
                placeholder="e.g. 648.99"
                className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>

            {/* City Population */}
            <div>
              <label className="block font-medium text-gray-700">City Population</label>
              <input
                type="number"
                name="city_pop"
                value={formData.city_pop}
                onChange={handleChange}
                placeholder="e.g. 686"
                className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>

            {/* Gender */}
            <div>
              <label className="block font-medium text-gray-700">Gender</label>
              <select
                name="gender"
                value={formData.gender}
                onChange={handleChange}
                className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
              >
                <option value="M">Male</option>
                <option value="F">Female</option>
              </select>
            </div>

            {/* Customer Latitude */}
            <div>
              <label className="block font-medium text-gray-700">Customer Latitude</label>
              <input
                type="number"
                step="0.000001"
                name="lat"
                value={formData.lat}
                onChange={handleChange}
                placeholder="e.g. 34.5444"
                className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>

            {/* Customer Longitude */}
            <div>
              <label className="block font-medium text-gray-700">Customer Longitude</label>
              <input
                type="number"
                step="0.000001"
                name="long"
                value={formData.long}
                onChange={handleChange}
                placeholder="e.g. -102.1069"
                className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>

            {/* Merchant Latitude */}
            <div>
              <label className="block font-medium text-gray-700">Merchant Latitude</label>
              <input
                type="number"
                step="0.000001"
                name="merch_lat"
                value={formData.merch_lat}
                onChange={handleChange}
                placeholder="e.g. 34.80193"
                className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>

            {/* Merchant Longitude */}
            <div>
              <label className="block font-medium text-gray-700">Merchant Longitude</label>
              <input
                type="number"
                step="0.000001"
                name="merch_long"
                value={formData.merch_long}
                onChange={handleChange}
                placeholder="e.g. -102.200268"
                className="w-full mt-2 p-3 rounded-xl border border-gray-300 focus:ring-2 focus:ring-indigo-500"
                required
              />
            </div>

          </div>

          {/* Submit */}
          <div className="text-center">
            <button
              type="submit"
              disabled={loading}
              className="px-10 py-4 bg-indigo-600 text-white text-lg font-bold rounded-xl shadow-lg hover:bg-indigo-700 transition duration-300 disabled:opacity-50"
            >
              {loading ? "Predicting..." : "Predict"}
            </button>
          </div>
        </form>

        {/* Result */}
        {result && (
          <div className={`mt-10 text-center p-6 rounded-2xl ${result.is_fraud === 1
              ? "bg-red-50 border border-red-200"
              : "bg-green-50 border border-green-200"
            }`}>
            <h2 className="text-2xl font-bold text-gray-700 mb-4">Prediction Result</h2>

            <p className={`text-4xl font-extrabold ${result.is_fraud === 1 ? "text-red-600" : "text-green-600"
              }`}>
              {result.is_fraud === 1 ? "FRAUD DETECTED" : "LEGITIMATE"}
            </p>

            <p className="text-gray-600 mt-3 text-lg">
              Fraud Probability:{" "}
              <span className="font-bold text-indigo-700">
                {(result.fraud_probability * 100).toFixed(2)}%
              </span>
            </p>

            {/* Probability Bar */}
            <div className="mt-4 w-full bg-gray-200 rounded-full h-4 max-w-md mx-auto">
              <div
                className={`h-4 rounded-full transition-all duration-700 ${result.is_fraud === 1 ? "bg-red-500" : "bg-green-500"
                  }`}
                style={{ width: `${(result.fraud_probability * 100).toFixed(2)}%` }}
              />
            </div>
            <p className="text-sm text-gray-400 mt-1">
              {(result.fraud_probability * 100).toFixed(2)}% fraud probability
            </p>

            {/* ✅ Shows which model was used */}
            <p className="text-sm text-gray-500 mt-3">
              Model used:{" "}
              <span className="font-semibold text-indigo-600">{result.model_used}</span>
            </p>
          </div>
        )}

        {/* Error */}
        {error && result === null && !loading && (
          <div className="mt-6 text-center text-red-500 font-medium whitespace-pre-line">
            {error}
          </div>
        )}

      </div>
    </div>
  );
};

export default HomePage;